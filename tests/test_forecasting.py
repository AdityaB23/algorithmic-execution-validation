import numpy as np
import pandas as pd
import pytest

from algo_execution_validation.forecasting import (
    estimate_historical_volume_profile,
    profile_wape_pct,
)


def test_estimated_profile_is_normalised():
    data = pd.DataFrame(
        {
            "day": [0, 0, 1, 1],
            "interval": [0, 1, 0, 1],
            "volume": [60.0, 40.0, 50.0, 50.0],
        }
    )
    profile = estimate_historical_volume_profile(data)
    assert np.all(profile >= 0)
    assert np.isclose(profile.sum(), 1.0)
    assert np.allclose(profile, [0.55, 0.45])


def test_profile_wape_is_zero_for_exact_profile():
    actual = np.array([20.0, 30.0, 50.0])
    forecast = np.array([0.2, 0.3, 0.5])
    assert profile_wape_pct(actual, forecast) == pytest.approx(0.0)


def test_profile_wape_is_positive_for_misspecified_profile():
    actual = np.array([20.0, 30.0, 50.0])
    forecast = np.array([0.5, 0.3, 0.2])
    assert profile_wape_pct(actual, forecast) > 0.0


def test_estimator_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing columns"):
        estimate_historical_volume_profile(pd.DataFrame({"day": [0]}))


def test_estimator_rejects_non_positive_volumes():
    data = pd.DataFrame({"day": [0, 0], "interval": [0, 1], "volume": [10, 0]})
    with pytest.raises(ValueError, match="positive"):
        estimate_historical_volume_profile(data)


def test_profile_wape_rejects_invalid_weights():
    with pytest.raises(ValueError, match="sum to one"):
        profile_wape_pct(np.array([1.0, 2.0]), np.array([0.2, 0.2]))
