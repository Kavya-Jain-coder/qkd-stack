"""Entanglement-based QKD with a CHSH test (E91 / device-independent QKD).

Protocol (Ekert, PRL 67, 661 (1991); DI version: Acin et al., PRL 98, 230501 (2007)):
the source emits |Phi+> = (|00> + |11>)/sqrt(2). Each party measures a spin observable
cos(t) Z + sin(t) X at a randomly chosen angle t:

    Alice  A0 = 0      A1 = pi/2
    Bob    B0 = 0      B1 = pi/4     B2 = -pi/4

* Key rounds: (A0, B0). Outcomes are perfectly correlated for |Phi+>.
* Test rounds: A in {A0, A1}, B in {B1, B2}. For |Phi+>, E(a, b) = cos(t_a - t_b) and
      S = E(A0,B1) + E(A0,B2) + E(A1,B1) - E(A1,B2) = 2 sqrt(2).
  Any local (classical) model, including devices pre-programmed by Eve, has S <= 2.

Device independence: security follows from the observed S and Q alone, with no model of
the source or the measurement devices. ``CompromisedDevices`` demonstrates why: Eve can
fake perfect key correlations (Q = 0) with a classical strategy she fully knows, and only
the CHSH value exposes it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from scipy.stats import norm

from .bb84 import SiftedKey

ALICE_ANGLES = (0.0, np.pi / 2)
BOB_ANGLES = (0.0, np.pi / 4, -np.pi / 4)
KEY_SETTINGS = (0, 0)
CHSH_TERMS = {(0, 1): +1, (0, 2): +1, (1, 1): +1, (1, 2): -1}  # (a, b) -> sign
TSIRELSON = 2 * np.sqrt(2)


@dataclass(frozen=True)
class E91Rounds:
    alice_settings: np.ndarray
    bob_settings: np.ndarray
    alice_out: np.ndarray  # bits; bit 0 <-> eigenvalue +1
    bob_out: np.ndarray
    compromised: np.ndarray | None = None  # rounds produced by Eve's classical devices

    @property
    def n(self) -> int:
        return len(self.alice_settings)


@dataclass(frozen=True)
class CHSHEstimate:
    s: float
    sigma: float
    correlators: dict
    counts: dict

    def lower_bound(self, confidence: float) -> float:
        """Gaussian one-sided lower confidence bound (finite-key module replaces this)."""
        return self.s - norm.ppf(confidence) * self.sigma

    @property
    def violation_sigmas(self) -> float:
        if self.sigma > 0:
            return (self.s - 2) / self.sigma
        return float("inf") if self.s > 2 else 0.0


# --------------------------------------------------------------------------- #
# Quantum layer
# --------------------------------------------------------------------------- #
def e91_circuit(a: int, b: int) -> QuantumCircuit:
    qa, qb = QuantumRegister(1, "alice_q"), QuantumRegister(1, "bob_q")
    ca, cb = ClassicalRegister(1, "alice"), ClassicalRegister(1, "bob")
    qc = QuantumCircuit(qa, qb, ca, cb, name=f"e91_A{a}_B{b}")
    qc.h(qa[0])
    qc.cx(qa[0], qb[0])
    qc.barrier()
    qc.id(qa[0])  # channel to Alice
    qc.id(qb[0])  # channel to Bob
    qc.barrier()
    # +1 eigenstate of cos(t)Z + sin(t)X is RY(t)|0>, so RY(-t) maps the measurement to Z.
    if ALICE_ANGLES[a]:
        qc.ry(-ALICE_ANGLES[a], qa[0])
    if BOB_ANGLES[b]:
        qc.ry(-BOB_ANGLES[b], qb[0])
    qc.measure(qa[0], ca[0])
    qc.measure(qb[0], cb[0])
    return qc


def _bits(pub_result, name, expected):
    s = getattr(pub_result.data, name).get_bitstrings()
    if len(s) != expected:
        raise RuntimeError(f"expected {expected} shots, got {len(s)}")
    return np.fromiter((int(x) for x in s), dtype=np.uint8, count=expected)


def run_e91_quantum(alice_settings, bob_settings, sampler, pass_manager=None):
    n = len(alice_settings)
    kind = alice_settings.astype(int) * 3 + bob_settings.astype(int)
    groups, circuits = [], []
    for k in np.unique(kind):
        groups.append(np.flatnonzero(kind == k))
        circuits.append(e91_circuit(k // 3, k % 3))
    if pass_manager is not None:
        circuits = pass_manager.run(circuits)
    result = sampler.run([(qc, None, len(idx)) for qc, idx in zip(circuits, groups)]).result()
    a_out, b_out = np.empty(n, np.uint8), np.empty(n, np.uint8)
    for idx, pr in zip(groups, result):
        a_out[idx] = _bits(pr, "alice", len(idx))
        b_out[idx] = _bits(pr, "bob", len(idx))
    return a_out, b_out


class CompromisedDevices:
    """Eve replaces the source and pre-programs the measurement devices on a fraction f
    of rounds: both devices output a shared random bit lambda, whatever the setting.

    That is a local deterministic strategy: key rounds are perfectly correlated (Q = 0)
    and Eve knows every output, but those rounds contribute S = 2 exactly, so the
    mixture has S = (1 - f) * 2 sqrt(2) + 2 f.
    """

    def __init__(self, fraction: float):
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be in [0, 1]")
        self.fraction = fraction

    def __repr__(self):
        return f"CompromisedDevices(f={self.fraction})"


def generate_e91_rounds(
    n: int, sampler, rng: np.random.Generator, pass_manager=None, attack: CompromisedDevices | None = None,
    p_key: float | None = None,
) -> E91Rounds:
    """``p_key``: probability Bob picks B0 (B1, B2 share the rest). None = uniform (1/3)."""
    a_set = rng.integers(0, len(ALICE_ANGLES), n, dtype=np.uint8)
    if p_key is None:
        b_set = rng.integers(0, len(BOB_ANGLES), n, dtype=np.uint8)
    else:
        b_set = rng.choice(3, size=n, p=[p_key, (1 - p_key) / 2, (1 - p_key) / 2]).astype(np.uint8)
    a_out, b_out = np.empty(n, np.uint8), np.empty(n, np.uint8)
    fake = (rng.random(n) < attack.fraction) if attack is not None else np.zeros(n, dtype=bool)
    honest = ~fake
    if honest.any():
        a_out[honest], b_out[honest] = run_e91_quantum(a_set[honest], b_set[honest], sampler, pass_manager)
    if fake.any():
        lam = rng.integers(0, 2, int(fake.sum()), dtype=np.uint8)
        a_out[fake] = lam
        b_out[fake] = lam
    return E91Rounds(a_set, b_set, a_out, b_out, fake if attack is not None else None)


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def correlator(a_out: np.ndarray, b_out: np.ndarray) -> float:
    """E = <(-1)^a (-1)^b> = P(same) - P(different)."""
    return float(np.mean(np.where(a_out == b_out, 1.0, -1.0))) if len(a_out) else float("nan")


def estimate_chsh(rounds: E91Rounds) -> CHSHEstimate:
    s, var, corr, counts = 0.0, 0.0, {}, {}
    for (a, b), sign in CHSH_TERMS.items():
        m = (rounds.alice_settings == a) & (rounds.bob_settings == b)
        e = correlator(rounds.alice_out[m], rounds.bob_out[m])
        n_ab = int(m.sum())
        corr[(a, b)], counts[(a, b)] = e, n_ab
        s += sign * e
        var += (1 - e**2) / n_ab if n_ab else np.inf
    return CHSHEstimate(s, float(np.sqrt(var)), corr, counts)


def key_rounds(rounds: E91Rounds) -> SiftedKey:
    keep = np.flatnonzero((rounds.alice_settings == KEY_SETTINGS[0]) & (rounds.bob_settings == KEY_SETTINGS[1]))
    return SiftedKey(rounds.alice_out[keep], rounds.bob_out[keep], keep)


# --------------------------------------------------------------------------- #
# Theory
# --------------------------------------------------------------------------- #
def werner_visibility(depolarizing_p: float | np.ndarray) -> float | np.ndarray:
    """Independent depolarizing p on each qubit shrinks every correlator by (1 - p)^2."""
    return (1 - np.asarray(depolarizing_p)) ** 2


def werner_chsh(v):
    return TSIRELSON * np.asarray(v)


def werner_qber(v):
    return (1 - np.asarray(v)) / 2


def compromised_chsh(f):
    return (1 - np.asarray(f)) * TSIRELSON + 2 * np.asarray(f)
