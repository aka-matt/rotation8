import unittest

import numpy as np
import pandas as pd

from rotation import build_signals, simulate, strategy_settings
from rotation_weights import log_total_returns, target_weights


def weights(current, reference, power=-1.0, base=None):
    if base is None:
        base = np.full(len(current), 1 / len(current))
    return target_weights(np.log(current) - np.log(reference), base, power)


def market(path):
    prices = pd.DataFrame(path, index=pd.date_range("2024-01-02", periods=len(path)), dtype=float)
    return prices, prices * 0, prices * 0 + 1


def ideal(path, power=None, fee=0):
    prices, dividends, splits = market(path)
    base = np.full(prices.shape[1], 1 / prices.shape[1])
    relative = log_total_returns(prices, dividends, splits)
    signals = {} if power is None else {
        day: (day, target_weights(relative.loc[day], base, power))
        for day in prices.index[1:-1]
    }
    return simulate(prices, dividends, splits, 100, fee, set(), signals=signals)


class WeightTests(unittest.TestCase):
    def test_initial_weights(self):
        np.testing.assert_allclose(weights([100, 100], [100, 100]), [.5, .5])

    def test_standard_inverse(self):
        result = weights([125, 80], [100, 100])
        np.testing.assert_allclose(result, [40 / 102.5, 62.5 / 102.5])
        np.testing.assert_allclose(102.5 * result, [40, 62.5])

    def test_three_assets(self):
        result = target_weights(np.log([2, 1, .5]), [1 / 3] * 3)
        np.testing.assert_allclose(result, np.array([1, 2, 4]) / 7)
        self.assertAlmostEqual(result.sum(), 1)

    def test_equal_weight(self):
        np.testing.assert_allclose(weights([120, 2, 847], [3, 5, 1], 0), [1 / 3] * 3)

    def test_p_one_tracks_buy_and_hold(self):
        path = [[100, 100], [125, 80], [100, 100], [150, 150]]
        result = ideal(path, 1)
        np.testing.assert_allclose(result.nav, ideal(path).nav)
        np.testing.assert_allclose(result.traded_usd, [100, 0, 0, 0])

    def test_different_price_scales(self):
        np.testing.assert_allclose(weights([200, 1000], [100, 500]), [.5, .5])

    def test_ideal_final_values(self):
        path = [[100, 100], [125, 80], [100, 100], [150, 150]]
        for power, expected in [(None, 150), (0, 157.59375), (-1, 165.1875)]:
            with self.subTest(power=power):
                self.assertAlmostEqual(ideal(path, power).nav.iloc[-1], expected)

    def test_repeated_cycles(self):
        k, n = 1.5, 5
        path = [[100, 100]] + [[100 * k, 100 / k], [100, 100]] * n
        for power, multiplier in [(None, 1), (0, ((k + 1/k)**2 / 4)**n), (-1, ((k*k + 1/(k*k))/2)**n)]:
            with self.subTest(power=power):
                self.assertAlmostEqual(ideal(path, power).nav.iloc[-1], 100 * multiplier)

    def test_synchronous_prices(self):
        path = [[100, 500], [120, 600], [90, 450], [160, 800]]
        for power in [0, -1]:
            np.testing.assert_allclose(ideal(path, power).nav, ideal(path).nav)

    def test_transaction_costs(self):
        # Flat final marks isolate the cost on initial purchase and the rebalance.
        path = [[100, 100], [125, 80], [125, 80]]
        fee = .01
        result = ideal(path, -1, fee)
        self.assertLess(result.nav.iloc[-1], ideal(path, -1).nav.iloc[-1])
        self.assertAlmostEqual(result.nav.iloc[0], 100 / 1.01)
        self.assertAlmostEqual(result.nav.iloc[1], result.nav.iloc[0] * 1.025 - result.trade_cost.iloc[1])
        np.testing.assert_allclose(result.trade_cost, fee * result.traded_usd)
        self.assertTrue((result.cash >= 0).all())

    def test_extreme_and_invalid_inputs(self):
        for p in [-1e308, -1000, 0, 1000, 1e308]:
            result = weights([1e-308, 1e308, 1], [1e308, 1e-308, 1], p, [.5, .5, 0])
            self.assertTrue(np.isfinite(result).all())
            self.assertTrue((result >= 0).all())
            self.assertAlmostEqual(result.sum(), 1)
            self.assertEqual(result[2], 0)
        for price in [np.nan, np.inf, -1, 0]:
            prices, dividends, splits = market([[price, 100], [100, 100]])
            with self.assertRaisesRegex(ValueError, "positive finite"):
                log_total_returns(prices, dividends, splits)
        for p in [np.nan, np.inf, True, "1"]:
            with self.assertRaisesRegex(ValueError, "power"):
                target_weights([0, 0], [.5, .5], p)
        for base in [[-.3, 1.3], [.3, .3], [np.nan, .5], [np.inf, .5]]:
            with self.assertRaisesRegex(ValueError, "base_weights"):
                target_weights([0, 0], base)
        with self.assertRaisesRegex(ValueError, "log relative"):
            target_weights([0, np.nan], [.5, .5])

    def test_future_price_does_not_change_prior_signals_or_trades(self):
        def run(path):
            prices, dividends, splits = market(path)
            closes = pd.Series(prices.index.tz_localize("UTC") + pd.Timedelta(hours=21), index=prices.index)
            base = np.array([.5, .5])
            signals = build_signals(log_total_returns(prices, dividends, splits), set(prices.index[1:]), base, -1)
            records = []
            simulate(prices, dividends, splits, 100, .01, set(), signals=signals, audit=records, closes=closes)
            return signals, pd.DataFrame(records), prices.index
        path = [[100, 100], [125, 80], [130, 81], [100, 100], [150, 150]]
        original, before, days = run(path)
        changed, after, _ = run(path[:3] + [[400, 2]] + path[4:])
        self.assertFalse((before.loc[before.date == days[1], "shares_traded"] != 0).any())
        later = before[(before.date == days[2])]
        self.assertTrue((later.execution_time > later.signal_price_time).all())
        self.assertEqual(later.execution_price.tolist(), [130, 81])
        np.testing.assert_allclose(original[days[3]][1], changed[days[3]][1])
        pd.testing.assert_frame_equal(before[before.date < days[3]], after[after.date < days[3]])
        self.assertFalse(np.allclose(original[days[4]][1], changed[days[4]][1]))

    def test_custom_base_weights(self):
        np.testing.assert_allclose(weights([125, 80], [100, 100], -1, [.7, .3]), np.array([.56, .375]) / .935)
        np.testing.assert_allclose(weights([125, 80], [100, 100], 0, [.7, .3]), [.7, .3])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            strategy_settings({"strategy_type": "inverse_price_weighting", "base_weights": {"A": 1}}, ["A", "B"])

    def test_splits_dividends_and_fixed_reference(self):
        prices, dividends, splits = market([[100, 100], [49, 100], [55, 100]])
        dividends.iloc[0, 0] = 10  # No position and no return before the first close.
        dividends.iloc[1, 0] = 2
        splits.iloc[1, 0] = 2
        relatives = log_total_returns(prices, dividends, splits)
        np.testing.assert_allclose(np.exp(relatives.iloc[:, 0]), [1, 1, 55/49])
        result = simulate(prices, dividends, splits, 100, 0, set())
        np.testing.assert_allclose(result.nav, [100, 100, 106])
        np.testing.assert_allclose(result.dividend, [0, 1, 0])


if __name__ == "__main__":
    unittest.main()
