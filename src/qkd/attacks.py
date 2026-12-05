"""Eavesdropping attacks on BB84, their theoretical signatures, and detectability.

Label convention per round: 0 = Eve leaves the qubit alone, 1 = Eve acts in Z,
2 = Eve acts in X. Attacks receive ``basis = label - 1``.

Attacks
-------
InterceptResend(f)
    On a fraction f of rounds Eve measures in a random basis and resends the
    post-measurement state. Induced QBER f/4; Eve's information f/2 per sifted bit.

EntanglingProbe(theta)
    On every round Eve couples a fresh ancilla to the signal with a controlled-RY(theta),
    controlled in a random basis, and later measures the ancilla with the Helstrom
    measurement. theta interpolates from no attack (0) to a full CNOT copy (pi), trading
    disturbance against information smoothly:
        QBER  = (1 - cos(theta/2)) / 4
        I_AE  = (1/2) [1 - h((1 - sin(theta/2)) / 2)]
    Weaker than the optimal individual attack (Fuchs et al., PRA 56, 1163 (1997)),
    whose bound is ``optimal_individual_eve_info``.

Channel noise acts after Eve: with depolarizing p and Eve-induced flip rate e, the flips
are independent, so Q = e + p/2 - e*p.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.stats import binom

from .security import binary_entropy

Z_BASIS, X_BASIS = 0, 1


class Attack(ABC):
    n_ancillas: int = 0

    @abstractmethod
    def labels(self, n: int, rng: np.random.Generator) -> np.ndarray: ...

    @abstractmethod
    def interact(self, qc, basis: int, signal, ancillas, eve_bit) -> None:
        """Eve's operation on the signal before it enters the channel."""

    def readout(self, qc, basis: int, ancillas, eve_bit) -> None:
        """Eve's delayed measurement of her probe (after Bob). Default: nothing."""

    @staticmethod
    def eve_basis(labels: np.ndarray) -> np.ndarray:
        return labels.astype(int) - 1  # -1 where Eve did not act


def _random_labels(n: int, fraction: float, rng: np.random.Generator) -> np.ndarray:
    acted = rng.random(n) < fraction
    return np.where(acted, 1 + rng.integers(0, 2, n), 0).astype(np.uint8)


class InterceptResend(Attack):
    n_ancillas = 0

    def __init__(self, fraction: float = 1.0):
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be in [0, 1]")
        self.fraction = fraction

    def __repr__(self):
        return f"InterceptResend(f={self.fraction})"

    def labels(self, n, rng):
        return _random_labels(n, self.fraction, rng)

    def interact(self, qc, basis, signal, ancillas, eve_bit):
        # H·measure_Z·H = projective X measurement leaving the X eigenstate: measure + resend.
        if basis == X_BASIS:
            qc.h(signal)
        qc.measure(signal, eve_bit)
        if basis == X_BASIS:
            qc.h(signal)


class EntanglingProbe(Attack):
    n_ancillas = 1

    def __init__(self, theta: float):
        if not 0 <= theta <= np.pi:
            raise ValueError("theta must be in [0, pi]")
        self.theta = theta

    def __repr__(self):
        return f"EntanglingProbe(theta={self.theta:.4f})"

    def labels(self, n, rng):
        return _random_labels(n, 1.0, rng)

    def interact(self, qc, basis, signal, ancillas, eve_bit):
        if basis == X_BASIS:
            qc.h(signal)
        qc.cry(self.theta, signal, ancillas[0])
        if basis == X_BASIS:
            qc.h(signal)

    def readout(self, qc, basis, ancillas, eve_bit):
        # Ancilla is |0> (bit 0) or RY(theta)|0> (bit 1): Bloch vectors at polar angles 0 and
        # theta in the x-z plane. Helstrom measures along (v0 - v1), polar angle theta/2 - pi/2.
        alpha = self.theta / 2 - np.pi / 2
        qc.ry(-alpha, ancillas[0])
        qc.measure(ancillas[0], eve_bit)


# --------------------------------------------------------------------------- #
# Theory
# --------------------------------------------------------------------------- #
def combine_with_channel(eve_flip: float | np.ndarray, depolarizing_p: float | np.ndarray):
    """Total QBER from independent Eve-induced flips and a depolarizing channel."""
    return eve_flip + depolarizing_p / 2 - eve_flip * depolarizing_p


def intercept_resend_qber(f, depolarizing_p=0.0):
    return combine_with_channel(np.asarray(f) / 4, depolarizing_p)


def intercept_resend_eve_info(f):
    return np.asarray(f) / 2


def probe_qber(theta, depolarizing_p=0.0):
    return combine_with_channel((1 - np.cos(np.asarray(theta) / 2)) / 4, depolarizing_p)


def probe_eve_info(theta):
    return 0.5 * (1 - binary_entropy((1 - np.sin(np.asarray(theta) / 2)) / 2))


def optimal_individual_eve_info(qber):
    """Max Shannon info per sifted bit for an individual attack causing QBER D (D <= 1/2)."""
    d = np.clip(np.asarray(qber, dtype=float), 0, 0.5)
    return 1 - binary_entropy(0.5 + np.sqrt(d * (1 - d)))


# --------------------------------------------------------------------------- #
# Empirical information
# --------------------------------------------------------------------------- #
def mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    """Plug-in mutual information (bits) between two binary arrays."""
    n = len(x)
    if n == 0:
        return 0.0
    joint = np.zeros((2, 2))
    np.add.at(joint, (x.astype(int), y.astype(int)), 1)
    joint /= n
    px, py = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float(np.sum(joint[nz] * np.log2(joint[nz] / (px @ py)[nz])))


def eve_information(rounds, sifted) -> float:
    """Eve's information on the sifted key, bits per sifted bit.

    After the public basis announcement Eve knows, for each sifted round, whether she
    acted and whether her basis matched. That is side information, so
    I(A; E, G) = sum_g P(g) I(A; E | G = g), with g in {untouched, matched, mismatched}.
    """
    if rounds.attack_labels is None:
        return 0.0
    idx = sifted.round_indices
    eb = Attack.eve_basis(rounds.attack_labels[idx])
    a_basis = rounds.alice_bases[idx]
    a, e = rounds.alice_bits[idx], rounds.eve_results[idx]
    total = 0.0
    for mask in ((eb >= 0) & (eb == a_basis), (eb >= 0) & (eb != a_basis)):
        if mask.any():
            total += mask.mean() * mutual_information(a[mask], e[mask])
    return total


# --------------------------------------------------------------------------- #
# Detectability
# --------------------------------------------------------------------------- #
def detection_power(q_baseline: float, q_attack: float, n_sample: int, alpha: float) -> float:
    """Power of the one-sided exact binomial test 'QBER > baseline' at false-alarm rate alpha."""
    k_crit = 0 if q_baseline <= 0 else int(binom.isf(alpha, n_sample, q_baseline))
    return float(binom.sf(k_crit, n_sample, q_attack))


def min_detectable_intercept_fraction(
    depolarizing_p: float, n_sample: int, alpha: float = 0.01, power: float = 0.99
) -> float:
    """Smallest intercept-resend fraction f detected with the given power against a
    calibrated channel baseline Q0 = p/2. NaN if even f = 1 is not detectable."""
    q0 = depolarizing_p / 2

    def pw(f):
        return detection_power(q0, float(intercept_resend_qber(f, depolarizing_p)), n_sample, alpha)

    if pw(1.0) < power:
        return float("nan")
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if pw(mid) >= power else (mid, hi)
    return hi
