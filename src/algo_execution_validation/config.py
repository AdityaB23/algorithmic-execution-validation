"""Configuration and input validation for the research simulation."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    """Parameters controlling the deterministic synthetic experiment.

    Quantities are in arbitrary consistent units. Prices are illustrative and
    are not tied to a specific currency pair, instrument, or venue.
    """

    seed: int = 20261213
    n_intervals: int = 13
    n_train_days: int = 35
    n_test_days: int = 15
    n_stress_days: int = 15
    daily_market_volume: float = 100_000.0
    parent_order: float = 5_000.0
    max_participation: float = 0.10
    normal_volatility: float = 0.00015
    normal_spread_bps: float = 1.5
    impact_coefficient_bps: float = 5.0
    dirichlet_concentration: float = 120.0
    initial_price: float = 1.10

    def __post_init__(self) -> None:
        """Fail early on parameter combinations that cannot be simulated."""
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not isinstance(self.n_intervals, int) or self.n_intervals < 2:
            raise ValueError("n_intervals must be an integer of at least 2")
        for name in ("n_train_days", "n_test_days", "n_stress_days"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer of at least 1")

        positive_values = {
            "daily_market_volume": self.daily_market_volume,
            "parent_order": self.parent_order,
            "dirichlet_concentration": self.dirichlet_concentration,
            "initial_price": self.initial_price,
        }
        for name, value in positive_values.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

        if not math.isfinite(self.max_participation) or not (
            0 < self.max_participation <= 1
        ):
            raise ValueError("max_participation must be in (0, 1]")
        if not math.isfinite(self.normal_volatility) or self.normal_volatility < 0:
            raise ValueError("normal_volatility must be finite and non-negative")
        if not math.isfinite(self.normal_spread_bps) or self.normal_spread_bps <= 0:
            raise ValueError("normal_spread_bps must be finite and positive")
        if (
            not math.isfinite(self.impact_coefficient_bps)
            or self.impact_coefficient_bps < 0
        ):
            raise ValueError("impact_coefficient_bps must be finite and non-negative")
