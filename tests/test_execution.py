import numpy as np
import pandas as pd
import pytest

from algo_execution_validation.execution import execute_strategy, twap_weights


def sample_day():
    return pd.DataFrame(
        {
            "scenario": ["test"] * 3,
            "day": [0] * 3,
            "interval": [0, 1, 2],
            "volume": [100.0, 100.0, 100.0],
            "mid_price": [1.10, 1.101, 1.102],
            "spread_bps": [2.0, 2.0, 2.0],
            "decision_price": [1.10, 1.10, 1.10],
        }
    )


def test_twap_weights_sum_to_one():
    weights = twap_weights(5)
    assert len(weights) == 5
    assert np.isclose(weights.sum(), 1.0)


def test_execution_respects_participation_cap_and_order_accounting():
    metrics, schedule = execute_strategy(
        sample_day(),
        twap_weights(3),
        strategy="TWAP",
        parent_order=20.0,
        max_participation=0.10,
        impact_coefficient_bps=5.0,
    )
    assert metrics["executed_quantity"] + metrics["unfilled_quantity"] == pytest.approx(20.0)
    assert metrics["fill_rate_pct"] == pytest.approx(100.0)
    assert schedule["participation_rate"].max() <= 0.10 + 1e-12


def test_execution_carries_missed_target_forward_and_can_leave_residual():
    day = sample_day()
    day.loc[0, "volume"] = 10.0
    day.loc[1, "volume"] = 10.0
    day.loc[2, "volume"] = 10.0
    metrics, schedule = execute_strategy(
        day,
        np.array([0.8, 0.1, 0.1]),
        strategy="VWAP_forecast",
        parent_order=10.0,
        max_participation=0.10,
        impact_coefficient_bps=0.0,
    )
    assert schedule["executed_quantity"].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert metrics["unfilled_quantity"] == pytest.approx(7.0)
    assert metrics["fill_rate_pct"] == pytest.approx(30.0)


def test_execution_rejects_invalid_weights():
    with pytest.raises(ValueError, match="sum to one"):
        execute_strategy(
            sample_day(),
            np.array([0.2, 0.2, 0.2]),
            strategy="bad",
            parent_order=10,
            max_participation=0.1,
            impact_coefficient_bps=1,
        )


def test_execution_rejects_duplicate_intervals():
    day = sample_day()
    day.loc[2, "interval"] = 1
    with pytest.raises(ValueError, match="one row per interval"):
        execute_strategy(
            day,
            twap_weights(3),
            strategy="TWAP",
            parent_order=10,
            max_participation=0.1,
            impact_coefficient_bps=1,
        )


def test_execution_price_is_not_below_mid_for_buy_order():
    metrics, schedule = execute_strategy(
        sample_day(),
        twap_weights(3),
        strategy="TWAP",
        parent_order=10,
        max_participation=0.1,
        impact_coefficient_bps=2,
    )
    assert (schedule["execution_price"] >= schedule["mid_price"]).all()
