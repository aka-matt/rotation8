"""Run an equal-weight rotation and single-symbol benchmarks on local bars."""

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
            factor = event["new_shares"] / event["old_shares"]
            if not (math.isfinite(cash) and cash >= 0 and math.isfinite(factor) and factor > 0):
                raise ValueError(f"{directory.name}: invalid corporate action on {day.date()}")
            dividends.at[day] = cash
            splits.at[day] = factor
            seen.add(day)
    daily = pd.DataFrame({"close": closes.to_numpy(), "dividend": dividends, "split": splits})
    return daily


def allocate(values, cash, cost_rate):
    """Find the common position value after paying costs on actual turnover."""
    gross = values.sum() + cash
    low, high = 0.0, gross / len(values)
    for _ in range(52):
        target = (low + high) / 2
        fee = np.abs(target - values).sum() * cost_rate
        if target * len(values) + fee > gross:
            high = target
        else:
            low = target
    target = (low + high) / 2 if cost_rate else high
    turnover = np.abs(target - values).sum()
    return target, turnover, turnover * cost_rate


def simulate(prices, dividends, splits, initial, fee_rate, rebalance_days):
    shares = np.zeros(prices.shape[1])
    cash = initial
    rows = []
    for i, day in enumerate(prices.index):
        marks = prices.iloc[i].to_numpy()
        dividend = shares @ dividends.iloc[i].to_numpy()
        cash += dividend
        shares *= splits.iloc[i].to_numpy()
        values = shares * marks
        traded = i == 0 or day in rebalance_days
        turnover = fee = 0.0
        if traded:
            target, turnover, fee = allocate(values, cash, fee_rate)
            shares = target / marks
            cash = 0.0
        rows.append((shares @ marks + cash, cash, dividend, fee, turnover, traded))
    result = pd.DataFrame(
        rows, index=prices.index,
        columns=["nav", "cash", "dividend", "trade_cost", "traded_usd", "allocated"],
    )
    result["drawdown"] = result["nav"] / result["nav"].cummax().clip(lower=initial) - 1
    return result


def summarize(history, initial):
    final = history["nav"].iloc[-1]
    years = (history.index[-1] - history.index[0]).days / 365.2425
    returns = history["nav"].pct_change()
    return {
        "final_nav_usd": final,
        "profit_usd": final - initial,
        "total_return": final / initial - 1,
        "annualized_return": (final / initial) ** (1 / years) - 1,
        "max_drawdown": -history["drawdown"].min(),
        "annualized_volatility": returns.std() * math.sqrt(252),
        "dividends_usd": history["dividend"].sum(),
        "trade_costs_usd": history["trade_cost"].sum(),
        "traded_usd": history["traded_usd"].sum(),
        "rebalances": int(history["allocated"].sum()) - 1,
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
    if cfg["rebalance"] not in PERIODS:
        raise ValueError(f"rebalance must be one of {', '.join(PERIODS)}")

    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(start, end + dt.timedelta(days=10))
    sessions = schedule.loc[:str(end)]
    if len(sessions) < 2:
        raise ValueError("the backtest requires at least two trading sessions")
    periods = schedule.index.to_period(PERIODS[cfg["rebalance"]])
    period_ends = schedule.index[:-1][periods[:-1] != periods[1:]]
    rebalance_days = set(period_ends.intersection(sessions.index[:-1]))

    data_dir = config_path.parent / cfg["data_dir"] / "symbols"
    market = pd.concat(
        {symbol: load_symbol(data_dir / f"US.{symbol}", sessions) for symbol in symbols}, axis=1,
    )
    prices, dividends, splits = (market.xs(field, axis=1, level=1) for field in ("close", "dividend", "split"))
    histories = {"Equal weight": simulate(prices, dividends, splits, initial, fee_rate, rebalance_days)}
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
