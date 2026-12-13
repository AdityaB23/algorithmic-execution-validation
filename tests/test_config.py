import pytest

from algo_execution_validation.config import ProjectConfig


def test_default_config_is_valid():
    config = ProjectConfig()
    assert config.n_intervals == 13
    assert config.max_participation == 0.10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_intervals": 1},
        {"n_train_days": 0},
        {"n_test_days": 0},
        {"n_stress_days": 0},
        {"parent_order": 0},
        {"daily_market_volume": -1},
        {"max_participation": 0},
        {"max_participation": 1.1},
        {"normal_volatility": -0.1},
        {"normal_spread_bps": -0.1},
        {"impact_coefficient_bps": -0.1},
    ],
)
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        ProjectConfig(**kwargs)
