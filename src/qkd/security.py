"""Key-rate bounds. Week 1: asymptotic BB84 (Shor-Preskill). Finite-key and DI bounds come later."""

from __future__ import annotations

import numpy as np


def binary_entropy(p: float | np.ndarray) -> float | np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    h = np.nan_to_num(h, nan=0.0)
    return float(h) if h.ndim == 0 else h


def bb84_asymptotic_key_rate(qber: float | np.ndarray) -> float | np.ndarray:
    """Shor-Preskill: r = 1 - 2 h(Q), secret bits per sifted bit. Zero above Q ~ 11.0%."""
    r = np.maximum(0.0, 1.0 - 2.0 * np.asarray(binary_entropy(qber)))
    return float(r) if r.ndim == 0 else r


BB84_QBER_THRESHOLD = 0.110028  # root of 1 - 2h(Q) = 0
