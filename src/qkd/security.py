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


# --------------------------------------------------------------------------- #
# Device-independent QKD (CHSH)
# --------------------------------------------------------------------------- #
TSIRELSON_BOUND = 2 * np.sqrt(2)


def di_eve_holevo(s: float | np.ndarray) -> float | np.ndarray:
    """Upper bound on Eve's Holevo information about Alice's key bit, given CHSH value S
    (collective attacks): chi(S) = h((1 + sqrt((S/2)^2 - 1)) / 2).
    Acin et al., PRL 98, 230501 (2007); Pironio et al., NJP 11, 045021 (2009).
    Equals 1 for S <= 2 (no violation: no security) and 0 at Tsirelson's bound."""
    s = np.clip(np.asarray(s, dtype=float), 2.0, TSIRELSON_BOUND)
    chi = binary_entropy((1 + np.sqrt(np.maximum((s / 2) ** 2 - 1, 0.0))) / 2)
    return float(chi) if np.ndim(chi) == 0 else chi


def di_key_rate(qber, s):
    """Asymptotic DI key rate r = 1 - h(Q) - chi(S), clipped at 0."""
    r = np.maximum(0.0, 1 - np.asarray(binary_entropy(qber)) - np.asarray(di_eve_holevo(s)))
    return float(r) if np.ndim(r) == 0 else r
