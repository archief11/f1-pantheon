"""Shared numerical utilities for Pantheon feature construction."""

import numpy as np


def parse_lap_time(t: str | None) -> float:
    """Convert a lap time string into seconds."""

    if not isinstance(t, str) or not t.strip() or t == r"\N":
        return np.nan

    try:
        parts = t.strip().split(":")

        if len(parts) == 2:
            return float(parts[0]) * 60.0 + float(parts[1])

        return float(parts[0])

    except (ValueError, IndexError):
        return np.nan


def robust_scale(x) -> float:
    """Estimate dispersion using MAD with a standard deviation fallback."""

    x = np.asarray(x, dtype=float)

    med = np.median(x)

    mad = np.median(np.abs(x - med))

    scale = 1.4826 * mad

    if not np.isfinite(scale) or scale < 1e-8:
        scale = np.std(x, ddof=0)

    return max(float(scale), 1e-8)