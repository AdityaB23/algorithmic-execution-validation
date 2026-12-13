"""Synthetic intraday market-data generation."""

from __future__ import annotations

import numpy as np
import pandas as pd


MARKET_DATA_COLUMNS = [
    "scenario",
    "day",
    "interval",
    "volume",
    "volume_share",
    "mid_price",
    "spread_bps",
    "decision_price",
]


def base_volume_profile(n_intervals: int = 13) -> np.ndarray:
    """Return a stylised U-shaped intraday volume-share profile.

    The curve is illustrative. It is not an empirically estimated profile for
    FX, any other asset class, or a particular trading venue.
    """
    if n_intervals < 2:
        raise ValueError("n_intervals must be at least 2")
    x = np.linspace(-1.0, 1.0, n_intervals)
    profile = 0.55 + 0.75 * np.square(x)
    return profile / profile.sum()


def shifted_volume_profile(base_profile: np.ndarray) -> np.ndarray:
    """Create a stress profile with a larger share of volume mid-session."""
    base = _validate_profile(base_profile)
    x = np.linspace(-1.0, 1.0, len(base))
    middle_peak = np.exp(-0.5 * np.square(x / 0.42))
    middle_peak /= middle_peak.sum()
    shifted = 0.55 * base + 0.45 * middle_peak
    return shifted / shifted.sum()


def _validate_profile(profile: np.ndarray) -> np.ndarray:
    values = np.asarray(profile, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("profile must be a one-dimensional array with at least 2 values")
    if not np.isfinite(values).all():
        raise ValueError("profile must contain only finite values")
    if np.any(values <= 0) or not np.isclose(values.sum(), 1.0):
        raise ValueError("profile values must be positive and sum to one")
    return values


def simulate_market_days(
    n_days: int,
    profile: np.ndarray,
    rng: np.random.Generator,
    *,
    daily_volume_mean: float = 100_000.0,
    volatility: float = 0.00015,
    spread_bps: float = 1.5,
    dirichlet_concentration: float = 120.0,
    initial_price: float = 1.10,
    scenario: str = "normal",
) -> pd.DataFrame:
    """Generate synthetic day/interval market data.

    * Daily total volume is lognormally distributed.
    * Intraday volume shares are drawn from a Dirichlet distribution centred
      on ``profile``.
    * Mid-prices follow an uncalibrated lognormal random walk.
    * Bid-ask spreads vary lognormally around ``spread_bps``.

    This is a stylised data-generating process, not a calibrated model of any
    live financial market.
    """
    profile = _validate_profile(profile)
    if not isinstance(n_days, int) or n_days < 1:
        raise ValueError("n_days must be an integer of at least 1")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if not np.isfinite(daily_volume_mean) or daily_volume_mean <= 0:
        raise ValueError("daily_volume_mean must be finite and positive")
    if not np.isfinite(volatility) or volatility < 0:
        raise ValueError("volatility must be finite and non-negative")
    if not np.isfinite(spread_bps) or spread_bps <= 0:
        raise ValueError("spread_bps must be finite and positive")
    if not np.isfinite(dirichlet_concentration) or dirichlet_concentration <= 0:
        raise ValueError("dirichlet_concentration must be finite and positive")
    if not np.isfinite(initial_price) or initial_price <= 0:
        raise ValueError("initial_price must be finite and positive")

    rows: list[dict[str, float | int | str]] = []
    n_intervals = len(profile)

    for day in range(n_days):
        # Parameterisation preserves the requested arithmetic mean.
        daily_total = rng.lognormal(
            mean=np.log(daily_volume_mean) - 0.5 * 0.12**2,
            sigma=0.12,
        )
        realised_shares = rng.dirichlet(profile * dirichlet_concentration)
        volumes = daily_total * realised_shares

        returns = rng.normal(0.0, volatility, size=n_intervals)
        mid_prices = initial_price * np.exp(np.cumsum(returns))

        spreads = rng.lognormal(
            mean=np.log(spread_bps) - 0.5 * 0.10**2,
            sigma=0.10,
            size=n_intervals,
        )

        for interval in range(n_intervals):
            rows.append(
                {
                    "scenario": scenario,
                    "day": day,
                    "interval": interval,
                    "volume": float(volumes[interval]),
                    "volume_share": float(realised_shares[interval]),
                    "mid_price": float(mid_prices[interval]),
                    "spread_bps": float(spreads[interval]),
                    "decision_price": float(initial_price),
                }
            )

    return pd.DataFrame(rows, columns=MARKET_DATA_COLUMNS)
