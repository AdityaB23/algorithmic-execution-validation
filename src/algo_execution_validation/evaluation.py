"""Scenario evaluation, aggregation, and visual diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ProjectConfig
from .execution import execute_strategy, twap_weights
from .forecasting import profile_wape_pct


def evaluate_scenario(
    market_data: pd.DataFrame,
    forecast_weights: np.ndarray,
    config: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Backtest TWAP and forecast-driven VWAP-style execution by day."""
    if market_data.empty:
        raise ValueError("market_data must not be empty")

    expected_intervals = config.n_intervals
    all_metrics: list[dict[str, Any]] = []
    all_schedules: list[pd.DataFrame] = []

    for _, day_data in market_data.groupby("day", sort=True):
        day_data = day_data.sort_values("interval")
        actual_volumes = day_data["volume"].to_numpy(dtype=float)
        if len(actual_volumes) != expected_intervals:
            raise ValueError("each day must contain exactly config.n_intervals rows")
        if not np.array_equal(
            day_data["interval"].to_numpy(), np.arange(expected_intervals)
        ):
            raise ValueError("each day must contain all intervals in sequential order")

        forecast_error = profile_wape_pct(actual_volumes, forecast_weights)
        strategies = (
            ("TWAP", twap_weights(expected_intervals)),
            ("VWAP_forecast", forecast_weights),
        )
        for strategy_name, weights in strategies:
            metrics, schedule = execute_strategy(
                day_data,
                weights,
                strategy=strategy_name,
                parent_order=config.parent_order,
                max_participation=config.max_participation,
                impact_coefficient_bps=config.impact_coefficient_bps,
            )
            metrics["profile_wape_pct"] = forecast_error
            all_metrics.append(metrics)
            all_schedules.append(schedule)

    metrics_frame = pd.DataFrame(all_metrics)
    schedules_frame = pd.concat(all_schedules, ignore_index=True)
    summary = (
        metrics_frame.groupby(["scenario", "strategy"], as_index=False)
        .agg(
            n_days=("day", "nunique"),
            mean_profile_wape_pct=("profile_wape_pct", "mean"),
            mean_fill_rate_pct=("fill_rate_pct", "mean"),
            mean_shortfall_bps=("implementation_shortfall_bps", "mean"),
            std_shortfall_bps=("implementation_shortfall_bps", "std"),
            mean_max_participation_pct=("maximum_participation_pct", "mean"),
            mean_unfilled_quantity=("unfilled_quantity", "mean"),
        )
    )
    return metrics_frame, schedules_frame, summary


def _average_daily_profile(data: pd.DataFrame) -> np.ndarray:
    daily_totals = data.groupby("day")["volume"].transform("sum")
    shares = data["volume"] / daily_totals
    return (
        data.assign(_share=shares)
        .groupby("interval")["_share"]
        .mean()
        .sort_index()
        .to_numpy(dtype=float)
    )


def create_diagnostic_plots(
    normal_test_data: pd.DataFrame,
    stress_data: pd.DataFrame,
    forecast_weights: np.ndarray,
    normal_schedules: pd.DataFrame,
    all_metrics: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Create deterministic PNG diagnostics for the README and notebook."""
    output_dir.mkdir(parents=True, exist_ok=True)
    intervals = np.arange(len(forecast_weights))

    normal_profile = _average_daily_profile(normal_test_data)
    stress_profile = _average_daily_profile(stress_data)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(intervals, forecast_weights, marker="o", label="Training forecast")
    ax.plot(intervals, normal_profile, marker="o", label="Normal test average")
    ax.plot(intervals, stress_profile, marker="o", label="Volume-shift stress average")
    ax.set(
        xlabel="Intraday interval",
        ylabel="Share of daily volume",
        title="Forecast versus realised intraday volume profile",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "volume_profile.png", dpi=160)
    plt.close(fig)

    mean_execution = (
        normal_schedules.groupby(["strategy", "interval"])["executed_quantity"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    for strategy, group in mean_execution.groupby("strategy"):
        ax.plot(group["interval"], group["executed_quantity"], marker="o", label=strategy)
    ax.set(
        xlabel="Intraday interval",
        ylabel="Average executed quantity",
        title="Average execution schedule: TWAP versus forecast-driven VWAP",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "execution_schedule.png", dpi=160)
    plt.close(fig)

    scenario_order = list(all_metrics["scenario"].drop_duplicates())
    strategy_order = ["TWAP", "VWAP_forecast"]
    box_data: list[np.ndarray] = []
    labels: list[str] = []
    for scenario in scenario_order:
        for strategy in strategy_order:
            values = all_metrics.loc[
                (all_metrics["scenario"] == scenario)
                & (all_metrics["strategy"] == strategy),
                "implementation_shortfall_bps",
            ].dropna().to_numpy(dtype=float)
            box_data.append(values)
            labels.append(f"{scenario.replace('_', ' ')}\n{strategy}")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(box_data, showfliers=True)
    ax.set(
        ylabel="Implementation shortfall (bps; lower is better for a buy order)",
        title="Execution shortfall across normal and stressed scenarios",
    )
    ax.set_xticks(np.arange(1, len(labels) + 1), labels)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "shortfall_comparison.png", dpi=160)
    plt.close(fig)

    fill_summary = (
        all_metrics.groupby(["scenario", "strategy"])["fill_rate_pct"].mean().unstack()
    )
    ax = fill_summary.plot(kind="bar", figsize=(9, 5), rot=0)
    ax.set(
        ylabel="Mean fill rate (%)",
        xlabel="Scenario",
        title="Mean order completion",
    )
    ax.legend(title="Strategy")
    ax.grid(axis="y", alpha=0.2)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(output_dir / "fill_rate_comparison.png", dpi=160)
    plt.close(fig)
