from pathlib import Path

import numpy as np
import pandas as pd

from algo_execution_validation.config import ProjectConfig
from algo_execution_validation.pipeline import run_project


def test_pipeline_is_reproducible_and_writes_expected_outputs(tmp_path: Path):
    config = ProjectConfig(
        seed=123,
        n_intervals=5,
        n_train_days=6,
        n_test_days=3,
        n_stress_days=3,
    )
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    first = run_project(first_dir, config)
    second = run_project(second_dir, config)

    pd.testing.assert_frame_equal(first["summary"], second["summary"])
    pd.testing.assert_frame_equal(first["metrics"], second["metrics"])
    assert np.isclose(first["forecast_profile"]["forecast_volume_share"].sum(), 1.0)

    expected_files = {
        "run_config.json",
        "summary.csv",
        "daily_metrics.csv",
        "execution_schedules.csv",
        "forecast_profile.csv",
        "volume_profile.png",
        "execution_schedule.png",
        "shortfall_comparison.png",
        "fill_rate_comparison.png",
    }
    assert expected_files.issubset({path.name for path in first_dir.iterdir()})
    assert all((first_dir / filename).stat().st_size > 0 for filename in expected_files)


def test_pipeline_metrics_respect_order_and_participation_limits(tmp_path: Path):
    config = ProjectConfig(n_intervals=5, n_train_days=5, n_test_days=3, n_stress_days=3)
    results = run_project(tmp_path, config)
    metrics = results["metrics"]
    schedules = results["schedules"]

    assert (metrics["fill_rate_pct"] >= 0).all()
    assert (metrics["fill_rate_pct"] <= 100 + 1e-10).all()
    assert (metrics["unfilled_quantity"] >= 0).all()
    assert (schedules["participation_rate"] <= config.max_participation + 1e-10).all()
    assert (schedules["executed_quantity"] >= 0).all()
