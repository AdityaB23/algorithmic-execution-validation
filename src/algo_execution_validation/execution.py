"""Simplified interval-based execution strategies and cost calculations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


REQUIRED_EXECUTION_COLUMNS = {
    "scenario",
    "day",
    "interval",
    "volume",
    "mid_price",
    "spread_bps",
    "decision_price",
}


def twap_weights(n_intervals: int) -> np.ndarray:
    """Return equal interval weights for a TWAP schedule."""
    if n_intervals < 1:
        raise ValueError("n_intervals must be at least 1")
    return np.full(n_intervals, 1.0 / n_intervals, dtype=float)


def execute_strategy(
    day_data: pd.DataFrame,
    target_weights: np.ndarray,
    *,
    strategy: str,
    parent_order: float,
    max_participation: float,
    impact_coefficient_bps: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Simulate a buy-side parent order against interval-level market data.

    The algorithm targets cumulative quantities implied by ``target_weights``.
    Any missed cumulative target can be caught up in a later interval, subject
    to a maximum participation constraint.

    IMPORTANT: interval realised volume is used as an *ex-post capacity proxy*.
    A live algorithm would only know volume observed up to the current time.
    The simulation also uses a stylised temporary market-impact function; it
    is not calibrated to empirical market data.
    """
    missing = REQUIRED_EXECUTION_COLUMNS.difference(day_data.columns)
    if missing:
        raise ValueError(f"day_data is missing columns: {sorted(missing)}")
    if day_data.empty:
        raise ValueError("day_data must not be empty")
    if not np.isfinite(parent_order) or parent_order <= 0:
        raise ValueError("parent_order must be finite and positive")
    if not np.isfinite(max_participation) or not (0 < max_participation <= 1):
        raise ValueError("max_participation must be in (0, 1]")
    if not np.isfinite(impact_coefficient_bps) or impact_coefficient_bps < 0:
        raise ValueError("impact_coefficient_bps must be finite and non-negative")

    data = day_data.sort_values("interval").reset_index(drop=True)
    weights = np.asarray(target_weights, dtype=float)
    if weights.ndim != 1 or len(weights) != len(data):
        raise ValueError("target_weights length must equal number of intervals")
    if not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(
        weights.sum(), 1.0
    ):
        raise ValueError("target_weights must be finite, non-negative and sum to one")
    if data["interval"].duplicated().any():
        raise ValueError("day_data must contain one row per interval")
    if data["day"].nunique() != 1 or data["scenario"].nunique() != 1:
        raise ValueError("day_data must contain exactly one scenario and one day")

    numeric_columns = ["volume", "mid_price", "spread_bps", "decision_price"]
    for column in numeric_columns:
        values = data[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{column} must contain finite values")
    if (data["volume"] <= 0).any():
        raise ValueError("market volume must be positive")
    if (data["mid_price"] <= 0).any() or (data["decision_price"] <= 0).any():
        raise ValueError("prices must be positive")
    if (data["spread_bps"] < 0).any():
        raise ValueError("spread_bps must be non-negative")
    if not np.allclose(data["decision_price"], data["decision_price"].iloc[0]):
        raise ValueError("decision_price must be constant within a simulated day")

    target_quantities = parent_order * weights
    cumulative_targets = np.cumsum(target_quantities)
    executed_so_far = 0.0
    schedule_rows: list[dict[str, Any]] = []
    decision_price = float(data["decision_price"].iloc[0])

    for i, row in data.iterrows():
        market_volume = float(row["volume"])
        target_cumulative = float(cumulative_targets[i])
        desired_this_interval = max(0.0, target_cumulative - executed_so_far)
        interval_capacity = max_participation * market_volume
        quantity = min(
            desired_this_interval,
            interval_capacity,
            max(0.0, parent_order - executed_so_far),
        )

        participation = quantity / market_volume
        half_spread_bps = float(row["spread_bps"]) / 2.0
        impact_bps = impact_coefficient_bps * np.sqrt(participation)
        execution_price = float(row["mid_price"]) * (
            1.0 + (half_spread_bps + impact_bps) / 10_000.0
        )

        schedule_rows.append(
            {
                "scenario": row["scenario"],
                "day": int(row["day"]),
                "interval": int(row["interval"]),
                "strategy": strategy,
                "market_volume": market_volume,
                "target_quantity": float(target_quantities[i]),
                "cumulative_target": target_cumulative,
                "executed_quantity": float(quantity),
                "participation_rate": float(participation),
                "mid_price": float(row["mid_price"]),
                "execution_price": float(execution_price),
            }
        )
        executed_so_far += quantity

    schedule = pd.DataFrame(schedule_rows)
    executed_quantity = float(schedule["executed_quantity"].sum())
    unfilled_quantity = max(0.0, parent_order - executed_quantity)
    # Remove tiny floating-point residuals from a mathematically complete fill.
    if unfilled_quantity <= max(1.0, parent_order) * 1e-12:
        unfilled_quantity = 0.0
    terminal_mid = float(data["mid_price"].iloc[-1])

    executed_cost_vs_arrival = float(
        (
            schedule["executed_quantity"]
            * (schedule["execution_price"] - decision_price)
        ).sum()
    )
    # For a buy order, an unfilled quantity has an opportunity cost if the
    # terminal mid-price is above the arrival/decision price (and vice versa).
    unfilled_opportunity_cost = unfilled_quantity * (terminal_mid - decision_price)
    implementation_shortfall_bps = (
        (executed_cost_vs_arrival + unfilled_opportunity_cost)
        / (parent_order * decision_price)
        * 10_000.0
    )

    if executed_quantity > 0:
        execution_vwap = float(
            (schedule["executed_quantity"] * schedule["execution_price"]).sum()
            / executed_quantity
        )
    else:
        execution_vwap = float("nan")

    market_vwap_mid = float(
        (data["volume"] * data["mid_price"]).sum() / data["volume"].sum()
    )
    metrics: dict[str, Any] = {
        "scenario": str(data["scenario"].iloc[0]),
        "day": int(data["day"].iloc[0]),
        "strategy": strategy,
        "executed_quantity": executed_quantity,
        "unfilled_quantity": unfilled_quantity,
        "fill_rate_pct": min(100.0, executed_quantity / parent_order * 100.0),
        "implementation_shortfall_bps": float(implementation_shortfall_bps),
        "execution_vwap": execution_vwap,
        "market_vwap_mid": market_vwap_mid,
        "average_participation_pct": float(schedule["participation_rate"].mean() * 100.0),
        "maximum_participation_pct": float(schedule["participation_rate"].max() * 100.0),
    }
    return metrics, schedule
