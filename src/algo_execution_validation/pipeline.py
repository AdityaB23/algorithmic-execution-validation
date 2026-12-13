"""End-to-end orchestration for the synthetic execution experiment."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ProjectConfig
from .data import base_volume_profile, shifted_volume_profile, simulate_market_days
from .evaluation import create_diagnostic_plots, evaluate_scenario
from .forecasting import estimate_historical_volume_profile


def run_project(
    output_dir: str | Path = "outputs",
    config: ProjectConfig | None = None,
) -> dict[str, Any]:
    """Run the reproducible synthetic experiment and write CSV/PNG outputs.

    Returns a dictionary of data frames and the estimated forecast profile for
    interactive exploration in a notebook.
    """
    config = config or ProjectConfig()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Spawn independent generators so each sample is reproducible and is not
    # affected by the number of random draws consumed by another sample.
    seed_sequence = np.random.SeedSequence(config.seed)
    train_seed, normal_seed, stress_seed = seed_sequence.spawn(3)
    rng_train = np.random.default_rng(train_seed)
    rng_normal = np.random.default_rng(normal_seed)
    rng_stress = np.random.default_rng(stress_seed)

    baseline_profile = base_volume_profile(config.n_intervals)
    stress_profile = shifted_volume_profile(baseline_profile)

    shared_parameters = {
        "daily_volume_mean": config.daily_market_volume,
        "volatility": config.normal_volatility,
        "spread_bps": config.normal_spread_bps,
        "dirichlet_concentration": config.dirichlet_concentration,
        "initial_price": config.initial_price,
    }
    training_data = simulate_market_days(
        config.n_train_days,
        baseline_profile,
        rng_train,
        **shared_parameters,
        scenario="training",
    )
    normal_test_data = simulate_market_days(
        config.n_test_days,
        baseline_profile,
        rng_normal,
        **shared_parameters,
        scenario="normal_test",
    )
    stress_data = simulate_market_days(
        config.n_stress_days,
        stress_profile,
        rng_stress,
        **shared_parameters,
        scenario="volume_regime_shift",
    )

    forecast_weights = estimate_historical_volume_profile(training_data)
    normal_metrics, normal_schedules, _ = evaluate_scenario(
        normal_test_data, forecast_weights, config
    )
    stress_metrics, stress_schedules, _ = evaluate_scenario(
        stress_data, forecast_weights, config
    )

    all_metrics = pd.concat([normal_metrics, stress_metrics], ignore_index=True)
    all_schedules = pd.concat([normal_schedules, stress_schedules], ignore_index=True)
    summary = (
        all_metrics.groupby(["scenario", "strategy"], as_index=False)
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

    # Persist the exact configuration, synthetic input samples, and derived
    # outputs so a run can be inspected and reproduced.
    with (output_path / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(config), handle, indent=2, sort_keys=True)
        handle.write("\n")
    training_data.to_csv(output_path / "training_market_data.csv", index=False)
    normal_test_data.to_csv(output_path / "normal_test_market_data.csv", index=False)
    stress_data.to_csv(output_path / "stress_market_data.csv", index=False)
    all_metrics.to_csv(output_path / "daily_metrics.csv", index=False)
    all_schedules.to_csv(output_path / "execution_schedules.csv", index=False)
    summary.to_csv(output_path / "summary.csv", index=False)
    forecast_frame = pd.DataFrame(
        {
            "interval": np.arange(config.n_intervals),
            "forecast_volume_share": forecast_weights,
        }
    )
    forecast_frame.to_csv(output_path / "forecast_profile.csv", index=False)

    create_diagnostic_plots(
        normal_test_data,
        stress_data,
        forecast_weights,
        normal_schedules,
        all_metrics,
        output_path,
    )

    return {
        "training_data": training_data,
        "normal_test_data": normal_test_data,
        "stress_data": stress_data,
        "metrics": all_metrics,
        "schedules": all_schedules,
        "summary": summary,
        "forecast_profile": forecast_frame,
    }
