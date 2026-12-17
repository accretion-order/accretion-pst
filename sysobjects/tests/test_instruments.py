import unittest

import numpy as np

from syscore.exceptions import missingData
from sysobjects.instruments import instrumentCosts


class TestInstrumentCostsCalculateSrCost(unittest.TestCase):
    def setUp(self) -> None:
        self.costs = instrumentCosts(
            price_slippage=0.5,
            value_of_block_commission=2.0,
            percentage_cost=0.001,
            value_of_pertrade_commission=1.0,
        )

    def test_nonzero_inputs_preserve_sr_cost_ratio(self) -> None:
        # Slippage is 5 per block, commission is max(2, 1, 1) for one block.
        self.assertAlmostEqual(self.costs.calculate_sr_cost(10, 100, 20), 7 / 200)
        self.assertAlmostEqual(self.costs.calculate_sr_cost(10, 100, 20, 2), 14 / 200)
        self.assertEqual(instrumentCosts().calculate_sr_cost(10, 100, 20), 0.0)

    def test_invalid_multiplier_raises_value_error(self) -> None:
        for multiplier in (0.0, -10.0, np.nan, np.inf, -np.inf):
            with (
                self.subTest(multiplier=multiplier),
                self.assertRaisesRegex(ValueError, "multiplier"),
            ):
                self.costs.calculate_sr_cost(multiplier, 100, 10)

    def test_zero_volatility_raises_missing_data(self) -> None:
        for volatility in (0.0, np.float64(0.0)):
            with (
                self.subTest(volatility=volatility),
                self.assertRaisesRegex(missingData, "zero annualised volatility"),
            ):
                self.costs.calculate_sr_cost(10, 100, volatility)

    def test_invalid_volatility_raises_value_error(self) -> None:
        for volatility in (-1.0, np.inf, -np.inf):
            with self.subTest(volatility=volatility), self.assertRaises(ValueError):
                self.costs.calculate_sr_cost(10, 100, volatility)

    def test_nan_volatility_returns_nan(self) -> None:
        for volatility in (float("nan"), np.float64("nan")):
            with self.subTest(volatility=volatility):
                self.assertTrue(
                    np.isnan(self.costs.calculate_sr_cost(10, 100, volatility))
                )


if __name__ == "__main__":
    unittest.main()
