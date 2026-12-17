import unittest

import numpy as np
import pandas as pd

from syscore.pandas.strategy_functions import calculate_cost_deflator


class TestCostDeflator(unittest.TestCase):
    def test_valid_prices_produce_finite_deflator(self):
        index = pd.bdate_range("2020-01-01", periods=300)
        daily_moves = 0.2 + np.sin(np.arange(len(index)) / 7.0)
        prices = pd.Series(100.0 + np.cumsum(daily_moves), index=index)

        deflator = calculate_cost_deflator(prices)

        self.assertEqual(deflator.iloc[-1], 1.0)
        self.assertTrue(np.isfinite(deflator.dropna()).all())

    def test_flat_terminal_window_is_rejected(self):
        index = pd.bdate_range("2020-01-01", periods=500)
        changing_prices = np.linspace(100.0, 120.0, 120)
        flat_prices = np.full(len(index) - len(changing_prices), changing_prices[-1])
        prices = pd.Series(np.concatenate([changing_prices, flat_prices]), index=index)

        with self.assertRaisesRegex(ValueError, "terminal volatility"):
            calculate_cost_deflator(prices)

    def test_nonfinite_terminal_volatility_is_rejected(self):
        index = pd.bdate_range("2020-01-01", periods=400)
        prices = pd.Series(
            np.where(np.arange(len(index)) % 2 == 0, 0.0, 1e154), index=index
        )

        with self.assertRaisesRegex(ValueError, "non-finite terminal volatility"):
            calculate_cost_deflator(prices)

    def test_nonfinite_deflator_is_rejected(self):
        extreme_prices = np.where(np.arange(200) % 2 == 0, 0.0, 1e150)
        nonfinite_gap = np.full(220, np.inf)
        tiny_prices = np.where(np.arange(400) % 2 == 0, 0.0, 1e-160)
        price_values = np.concatenate([extreme_prices, nonfinite_gap, tiny_prices])
        index = pd.bdate_range("2020-01-01", periods=len(price_values))
        prices = pd.Series(price_values, index=index)

        with self.assertRaisesRegex(ValueError, "contains non-finite values"):
            calculate_cost_deflator(prices)

    def test_insufficient_history_remains_missing(self):
        index = pd.bdate_range("2020-01-01", periods=2)
        prices = pd.Series([100.0, 101.0], index=index)

        deflator = calculate_cost_deflator(prices)

        self.assertTrue(deflator.isna().all())


if __name__ == "__main__":
    unittest.main()
