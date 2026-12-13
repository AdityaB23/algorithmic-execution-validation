"""Intraday market-volume profile estimation and forecast diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_historical_volume_profile(training_data: pd.DataFrame) -> np.ndarray:
    """Estimate the average daily volume share for each intraday interval.

    The estimator forecasts the *shape* of the intraday volume profile. It does
    not forecast the total volume for a future day.
    """
    required = {"day", "interval", "volume"}
    missing = required.difference(training_data.columns)
    if missing:
        raise ValueError(f"training_data is missing columns: {sorted(missing)}")
    if training_data.empty:
        raise ValueError("training_data must not be empty")
    if training_data.duplicated(["day", "interval"]).any():
        raise ValueError("training_data must contain one observation per day and interval")
    interval_sets = training_data.groupby("day")["interval"].apply(
        lambda values: tuple(sorted(values.tolist()))
    )
    if interval_sets.nunique() != 1:
        raise ValueError("each training day must contain the same interval set")
    if training_data["volume"].isna().any() or not np.isfinite(
        training_data["volume"].to_numpy(dtype=float)
    ).all():
        raise ValueError("training volumes must be finite and non-missing")
    if (training_data["volume"] <= 0).any():
        raise ValueError("training volumes must be positive")

    daily_totals = training_data.groupby("day")["volume"].transform("sum")
    daily_shares = training_data["volume"] / daily_totals
    work = training_data.assign(_daily_share=daily_shares)
    profile = (
        work.groupby("interval")["_daily_share"].mean().sort_index().to_numpy(dtype=float)
    )
    if profile.size < 2 or not np.isfinite(profile).all() or profile.sum() <= 0:
        raise ValueError("could not estimate a valid volume profile")
    return profile / profile.sum()


def profile_wape_pct(
    actual_volumes: np.ndarray, forecast_weights: np.ndarray
) -> float:
    """Calculate WAPE (%) for profile shape, scaling by realised daily total.

    Because the model forecasts interval shares rather than total daily
    volume, this diagnostic multiplies the forecast shares by the realised
    daily total. It therefore isolates intraday *shape* error and is not a
    measure of total-volume forecasting accuracy.
    """
    actual = np.asarray(actual_volumes, dtype=float)
    weights = np.asarray(forecast_weights, dtype=float)
    if actual.ndim != 1 or weights.ndim != 1 or actual.shape != weights.shape:
        raise ValueError("actual_volumes and forecast_weights must be same-length vectors")
    if actual.size == 0 or not np.isfinite(actual).all() or not np.isfinite(weights).all():
        raise ValueError("actual_volumes and forecast_weights must be non-empty and finite")
    if np.any(actual < 0) or actual.sum() <= 0:
        raise ValueError("actual_volumes must be non-negative with positive total")
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("forecast_weights must be non-negative and sum to one")

    predicted = weights * actual.sum()
    return float(np.abs(actual - predicted).sum() / actual.sum() * 100.0)
