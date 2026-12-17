import pytest

from syscore.exceptions import missingData
from sysdata.config.configdata import Config
from sysdata.sim.sim_data import simData
from sysobjects.instruments import instrumentCosts
from systems.accounts.accounts_stage import Account
from systems.basesystem import System
from systems.forecast_combine import ForecastCombine


def cost_system(volatility: float, multiplier: float = 10.0) -> System:
    system = System(
        [Account(), ForecastCombine()], simData(), Config(dict(instruments=["X"]))
    )
    accounts = system.accounts
    accounts.get_raw_cost_data = lambda code: instrumentCosts(
        price_slippage=0.5, value_of_block_commission=2.0
    )
    accounts.get_value_of_block_price_move = lambda code: multiplier
    accounts._recent_average_price = lambda code: 100.0
    accounts._recent_average_annual_price_vol = lambda code: volatility
    accounts.get_rolls_per_year = lambda code: 4
    accounts.forecast_turnover = lambda code, rule: 10.0
    system.combForecast.get_trading_rule_list = lambda code: ["trend"]
    return system


def test_rule_screen_includes_trading_and_holding_costs() -> None:
    system = cost_system(20.0)
    accounts = system.accounts
    assert accounts.get_SR_trading_cost_only_given_turnover("X", 10.0) == pytest.approx(
        0.35
    )
    assert accounts.get_SR_holding_cost_only("X") == pytest.approx(0.28)
    assert accounts.get_SR_cost_given_turnover("X", 10.0) == pytest.approx(0.63)
    screen = system.combForecast._cheap_trading_rules_generic
    assert screen("X", 0.64) == ["trend"]
    assert screen("X", 0.62) == []
    assert screen("X", 0.34) == []


def test_zero_volatility_cannot_make_a_rule_cheap() -> None:
    system = cost_system(0.0)
    with pytest.raises(missingData):
        system.accounts.get_SR_trading_cost_only_given_turnover("X", 10.0)
    with pytest.raises(missingData):
        system.accounts.get_SR_holding_cost_only("X")
    with pytest.raises(missingData):
        system.combForecast._cheap_trading_rules_generic("X", 0.34)


def test_zero_multiplier_is_rejected_during_rule_selection() -> None:
    system = cost_system(20.0, multiplier=0.0)
    with pytest.raises(ValueError, match="multiplier"):
        system.combForecast._cheap_trading_rules_generic("X", 0.34)


def test_missing_cost_in_pool_cannot_make_a_rule_cheap() -> None:
    system = cost_system(20.0)
    system.config.forecast_cost_estimates["use_pooled_costs"] = True
    accounts = system.accounts
    accounts.has_same_rules_as_code = lambda code: ["X", "Y"]
    accounts.get_capped_forecast = lambda code, rule: [1.0]
    accounts._recent_average_annual_price_vol = lambda code: (
        0.0 if code == "Y" else 20.0
    )
    with pytest.raises(missingData):
        system.combForecast._cheap_trading_rules_generic("X", 0.5)
