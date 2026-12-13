import numpy as np
import pytest

from algo_execution_validation.data import (
    base_volume_profile,
    shifted_volume_profile,
    simulate_market_days,
)


def test_base_profile_is_positive_and_normalised():
    profile = base_volume_profile(13)
    assert np.all(profile > 0)
    assert np.isclose(profile.sum(), 1.0)


def test_stress_profile_is_positive_and_normalised():
    profile = shifted_volume_profile(base_volume_profile(13))
    assert np.all(profile > 0)
    assert np.isclose(profile.sum(), 1.0)


def test_simulation_is_reproducible():
    profile = base_volume_profile(5)
    first = simulate_market_days(3, profile, np.random.default_rng(42))
    second = simulate_market_days(3, profile, np.random.default_rng(42))
    assert first.equals(second)


def test_simulation_has_expected_shape_and_valid_values():
    data = simulate_market_days(4, base_volume_profile(5), np.random.default_rng(7))
    assert len(data) == 20
    assert (data["volume"] > 0).all()
    assert (data["mid_price"] > 0).all()
    assert (data["spread_bps"] > 0).all()
    assert np.allclose(data.groupby("day")["volume_share"].sum(), 1.0)


def test_invalid_profile_is_rejected():
    with pytest.raises(ValueError):
        shifted_volume_profile(np.array([0.2, 0.2, 0.2]))


def test_invalid_simulation_parameters_are_rejected():
    with pytest.raises(ValueError):
        simulate_market_days(0, base_volume_profile(5), np.random.default_rng(1))
