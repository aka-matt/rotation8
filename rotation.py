"""Run portfolio rotation and buy-and-hold benchmarks on local bars."""

import argparse
import datetime as dt
import json
import math
from pathlib import Path
import re
import tomllib

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from rotation_weights import log_total_returns, target_weights, validate_base_weights, validate_power


PERIODS = {
    "daily": "D",
    "weekly": "W-FRI",
    "monthly": "M",
    "quarterly": "Q",
    "yearly": "Y",
}


def load_symbol(directory, sessions):
    sources = [directory / "5m" / f"{year}.parquet" for year in sessions.index.year.unique()]
    prices = pd.concat(pd.read_parquet(path, columns=["close"]) for path in sources)["close"]
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.tz is None:
        raise ValueError(f"{directory.name}: expected timezone-aware bar timestamps")
    if not prices.index.is_unique:
        raise ValueError(f"{directory.name}: duplicate bar timestamps")
    closes = prices.reindex(pd.DatetimeIndex(sessions["market_close"]))
    invalid = ~np.isfinite(closes) | (closes <= 0)
    if invalid.any():
        days = sessions.index[invalid.to_numpy()].strftime("%Y-%m-%d")
        raise ValueError(f"{directory.name}: {len(days)} missing or invalid closes ({', '.join(days[:8])})")

    actions = json.loads((directory / "actions.json").read_text())["events"]
    dividends = pd.Series(0.0, index=sessions.index)
    splits = pd.Series(1.0, index=sessions.index)
    seen = set()
    for event in actions:
        day = pd.Timestamp(event["date"])
        if sessions.index[0] <= day <= sessions.index[-1]:
            if day not in sessions.index or day in seen:
                raise ValueError(f"{directory.name}: invalid or duplicate action date {day.date()}")
            cash = float(event["cash_per_share"])
            old, new = event["old_shares"], event["new_shares"]
            factor = new / old if old > 0 and new > 0 else 0
            if not (math.isfinite(cash) and cash >= 0 and math.isfinite(factor) and factor > 0):
                raise ValueError(f"{directory.name}: invalid corporate action on {day.date()}")
            dividends.at[day] = cash
            splits.at[day] = factor
            seen.add(day)
    daily = pd.DataFrame({"close": closes.to_numpy(), "dividend": dividends, "split": splits})
    return daily


def allocate(values, cash, cost_rate, weights):
    """Solve for invested NAV after paying costs on actual turnover."""
    gross = values.sum() + cash
    low, high = 0.0, gross
    if cost_rate:
        for _ in range(55):
            nav = (low + high) / 2
            cost = np.abs(weights * nav - values).sum() * cost_rate
            if nav + cost > gross:
                high = nav
            else:
                low = nav
    else:
        low = gross
    target = weights * low
    turnover = np.abs(target - values).sum()
    return target, turnover * cost_rate


def simulate(prices, dividends, splits, initial, fee_rate, rebalance_days,
             *, base=None, signals=None, audit=None, closes=None):
    base = np.full(prices.shape[1], 1 / prices.shape[1]) if base is None else base
    signals = {} if signals is None else signals
    shares = np.zeros(prices.shape[1])
    cash = initial
    rows = []
    number_of_trades = 0
    for i, day in enumerate(prices.index):
        marks = prices.iloc[i].to_numpy()
        dividend = shares @ dividends.iloc[i].to_numpy()
        cash += dividend
        shares *= splits.iloc[i].to_numpy()
        values = shares * marks
        signal_day, weights = signals.get(day, (None, base))
        allocated = i == 0 or day in rebalance_days or day in signals
        turnover = fee = 0.0
        changes = np.zeros_like(shares)
        traded = np.zeros_like(shares, dtype=bool)
        if allocated:
            target, fee = allocate(values, cash, fee_rate, weights)
            if np.max(np.abs(target - values)) > 8 * np.spacing(values.sum() + cash):
                new_shares = target / marks
                changes = new_shares - shares
                traded = changes != 0
                shares = new_shares
                turnover = np.abs(changes * marks).sum()
                fee = turnover * fee_rate
                cash = max(0.0, cash - (changes @ marks) - fee)
        nav = shares @ marks + cash
        rows.append((nav, cash, dividend, fee, turnover, allocated))
        number_of_trades += int(traded.sum())
        if audit is not None:
            for j, symbol in enumerate(prices.columns):
                audit.append({
                    "date": day, "symbol": symbol, "shares": shares[j],
                    "actual_weight": shares[j] * marks[j] / nav,
                    "target_weight": weights[j] if allocated else None,
                    "signal_time": closes.at[signal_day] if signal_day is not None else None,
                    "signal_price_time": closes.at[signal_day] if signal_day is not None else None,
                    "execution_time": closes.at[day] if traded[j] else None,
                    "execution_price": marks[j] if traded[j] else None,
                    "shares_traded": changes[j],
                    "trade_cost_usd": abs(changes[j] * marks[j]) * fee_rate,
                    "status": ("filled" if traded[j] else "no_change") if allocated else None,
                })
    result = pd.DataFrame(
        rows, index=prices.index,
        columns=["nav", "cash", "dividend", "trade_cost", "traded_usd", "allocated"],
    )
    result.attrs["number_of_trades"] = number_of_trades
    result["drawdown"] = result["nav"] / result["nav"].cummax().clip(lower=initial) - 1
    return result


def build_signals(log_relatives, signal_days, base, power):
    """Queue close-derived weights for the following trading session."""
    days = log_relatives.index
    return {
        days[i + 1]: (day, target_weights(log_relatives.iloc[i], base, power))
        for i, day in enumerate(days[:-1]) if day in signal_days
    }


def strategy_settings(cfg, symbols):
    strategy = cfg.get("strategy_type", "equal_weight")
    if strategy not in ("equal_weight", "inverse_price_weighting"):
        raise ValueError("strategy_type must be equal_weight or inverse_price_weighting")
    if strategy == "equal_weight":
        return strategy, None, None
    power = validate_power(cfg.get("power", -1.0))
    configured = cfg.get("base_weights", dict.fromkeys(symbols, 1 / len(symbols)))
    if not isinstance(configured, dict) or set(configured) != set(symbols):
        raise ValueError("base_weights must provide exactly one value per configured symbol")
    values = [configured[symbol] for symbol in symbols]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise ValueError("base_weights values must be numbers")
    return strategy, power, validate_base_weights(values)


def summarize(history, initial):
    final = history["nav"].iloc[-1]
    years = (history.index[-1] - history.index[0]).days / 365.2425
    returns = history["nav"].pct_change().dropna()
    volatility = returns.std()
    downside = np.sqrt(np.minimum(returns, 0).pow(2).mean())
    cagr = (final / initial) ** (1 / years) - 1
    drawdown = -history["drawdown"].min()
    return {
        "final_nav_usd": final,
        "profit_usd": final - initial,
        "total_return": final / initial - 1,
        "annualized_return": cagr,
        "max_drawdown": drawdown,
        "annualized_volatility": volatility * math.sqrt(252),
        "dividends_usd": history["dividend"].sum(),
        "trade_costs_usd": history["trade_cost"].sum(),
        "traded_usd": history["traded_usd"].sum(),
        "rebalances": int(history["allocated"].sum()) - 1,
        "sharpe_ratio": returns.mean() / volatility * math.sqrt(252) if volatility > 0 else np.nan,
        "sortino_ratio": returns.mean() / downside * math.sqrt(252) if downside > 0 else np.nan,
        "calmar_ratio": cagr / drawdown if drawdown > 0 else np.nan,
        "turnover": (history["traded_usd"] / (history["nav"] + history["trade_cost"])).sum(),
        "number_of_trades": history.attrs["number_of_trades"],
    }


def run(config_path):
    cfg = tomllib.loads(config_path.read_text())
    symbols = cfg["symbols"]
    if (not isinstance(symbols, list) or not symbols
            or any(not isinstance(s, str) or not re.fullmatch(r"[A-Z][A-Z0-9.-]*", s) for s in symbols)
            or len(set(symbols)) != len(symbols)):
        raise ValueError("symbols must be a nonempty list of unique uppercase ticker symbols")
    start, end = cfg["start_date"], cfg["end_date"]
    if type(start) is not dt.date or type(end) is not dt.date or start >= end:
        raise ValueError("start_date and end_date must be ordered TOML dates")
    initial, fee_rate = float(cfg["initial_capital"]), float(cfg["trade_cost_bps"]) / 10000
    if not (math.isfinite(initial) and initial > 0 and 0 <= fee_rate < 1):
        raise ValueError("initial capital must be positive and trade costs must be in [0, 10000) bps")
    strategy, power, base = strategy_settings(cfg, symbols)
    frequency = cfg.get("rebalance_frequency", cfg.get("rebalance"))
    if frequency not in PERIODS:
        raise ValueError(f"rebalance must be one of {', '.join(PERIODS)}")

    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(start, end + dt.timedelta(days=10))
    sessions = schedule.loc[:str(end)]
    if len(sessions) < 2:
        raise ValueError("the backtest requires at least two trading sessions")
    periods = schedule.index.to_period(PERIODS[frequency])
    period_ends = schedule.index[:-1][periods[:-1] != periods[1:]]
    rebalance_days = set(period_ends.intersection(sessions.index[:-1]))

    data_dir = config_path.parent / cfg["data_dir"] / "symbols"
    market = pd.concat(
        {symbol: load_symbol(data_dir / f"US.{symbol}", sessions) for symbol in symbols}, axis=1,
    )
    prices, dividends, splits = (market.xs(field, axis=1, level=1) for field in ("close", "dividend", "split"))
    histories = {}
    audits = {}
    if strategy == "inverse_price_weighting":
        log_relatives = log_total_returns(prices, dividends, splits)
        equal = np.full(len(symbols), 1 / len(symbols))
        comparisons = [
            (f"Inverse price weighting (p={power:g})", base, build_signals(log_relatives, rebalance_days, base, power)),
            ("Equal weight", equal, build_signals(log_relatives, rebalance_days, equal, 0.0)),
            ("Buy & hold", base, {}),
        ]
        for name, weights, signals in comparisons:
            audit = []
            histories[name] = simulate(
                prices, dividends, splits, initial, fee_rate, set(),
                base=weights, signals=signals, audit=audit, closes=sessions["market_close"],
            )
            details = pd.DataFrame(audit).set_index(["date", "symbol"])
            details["log_normalized_price"] = log_relatives.stack()
            with np.errstate(over="ignore", under="ignore"):
                normalized = np.exp(details["log_normalized_price"])
            details["normalized_price"] = normalized.where(np.isfinite(normalized) & (normalized > 0))
            audits[name] = details
    else:
        histories["Equal weight"] = simulate(prices, dividends, splits, initial, fee_rate, rebalance_days)

    for symbol in symbols:
        histories[symbol] = simulate(prices[[symbol]], dividends[[symbol]], splits[[symbol]], initial, fee_rate, set())

    summary = pd.DataFrame.from_dict(
        {name: summarize(history, initial) for name, history in histories.items()}, orient="index",
    )
    summary.index.name = "strategy"
    output = config_path.parent / cfg["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "summary.csv")
    pd.concat(histories, names=["strategy", "date"]).to_csv(output / "daily.csv")
    if audits:
        pd.concat(audits, names=["strategy"]).to_csv(output / "positions.csv")
    print(f"Trading sessions: {sessions.index[0].date()} to {sessions.index[-1].date()} ({len(sessions)})")
    columns = ["profit_usd", "total_return", "annualized_return", "max_drawdown", "dividends_usd"]
    formats = {key: "{:.2%}".format for key in columns[1:4]}
    formats.update({key: "{:,.2f}".format for key in ("profit_usd", "dividends_usd")})
    print(summary[columns].to_string(formatters=formats))
    print(f"Reports: {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("rotation.toml"))
    args = parser.parse_args()
    try:
        run(args.config)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Backtest error: {exc}\n")
