"""BB84 prepare-and-measure QKD: quantum layer, sifting and parameter estimation.

Design notes
------------
* Every round is a single-qubit experiment. There are only 8 distinct circuits
  (Alice's bit x Alice's basis x Bob's basis), so rounds are grouped by type and
  each type is submitted once with ``shots = #rounds of that type``. This is
  statistically identical to one circuit per round (shots are i.i.d.) and turns
  N hardware jobs into a single job of 8 PUBs.
* The circuits go through a ``SamplerV2`` primitive, so the same code runs on
  Aer (noiseless / noisy) and on IBM hardware via ``qiskit_ibm_runtime``.
* The quantum channel is an explicit ``id`` gate fenced by barriers. The barriers
  stop the transpiler from cancelling Alice's H against Bob's H, which would
  otherwise hide the channel from the experiment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from scipy.stats import beta

Z_BASIS, X_BASIS = 0, 1


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RawRounds:
    alice_bits: np.ndarray
    alice_bases: np.ndarray
    bob_bases: np.ndarray
    bob_results: np.ndarray

    @property
    def n(self) -> int:
        return len(self.alice_bits)


@dataclass(frozen=True)
class SiftedKey:
    alice: np.ndarray
    bob: np.ndarray
    round_indices: np.ndarray  # positions in the raw rounds that survived sifting


@dataclass(frozen=True)
class ParameterEstimate:
    n_sample: int
    n_errors: int
    qber: float          # point estimate from the disclosed sample
    qber_upper: float    # one-sided Clopper-Pearson upper bound
    confidence: float
    alice_key: np.ndarray  # remaining (undisclosed) key bits
    bob_key: np.ndarray


# --------------------------------------------------------------------------- #
# Quantum layer
# --------------------------------------------------------------------------- #
def random_choices(n: int, rng: np.random.Generator):
    """Alice's bits, Alice's bases, Bob's bases. (Classical PRNG: fine for emulation,
    a real deployment needs a certified RNG; see the E91 module for a DI source.)"""
    return (
        rng.integers(0, 2, n, dtype=np.uint8),
        rng.integers(0, 2, n, dtype=np.uint8),
        rng.integers(0, 2, n, dtype=np.uint8),
    )


def bb84_circuit(bit: int, alice_basis: int, bob_basis: int) -> QuantumCircuit:
    """Alice prepares |bit> in her basis, the qubit crosses the channel, Bob measures."""
    a, b = "ZX"[alice_basis], "ZX"[bob_basis]
    qc = QuantumCircuit(1, 1, name=f"bb84_{bit}{a}_{b}")
    if bit:
        qc.x(0)
    if alice_basis == X_BASIS:
        qc.h(0)
    qc.barrier()
    qc.id(0)  # quantum channel (noise / eavesdropper attach here)
    qc.barrier()
    if bob_basis == X_BASIS:
        qc.h(0)
    qc.measure(0, 0)
    return qc


def run_quantum(
    alice_bits: np.ndarray,
    alice_bases: np.ndarray,
    bob_bases: np.ndarray,
    sampler,
    pass_manager=None,
) -> np.ndarray:
    """Execute all rounds on a SamplerV2 and return Bob's measurement results.

    ``pass_manager`` (e.g. from ``generate_preset_pass_manager(backend=...)``) is
    required for real hardware, which only accepts ISA circuits.
    """
    n = len(alice_bits)
    round_type = (alice_bits.astype(int) << 2) | (alice_bases.astype(int) << 1) | bob_bases
    groups, circuits = [], []
    for t in np.unique(round_type):
        groups.append(np.flatnonzero(round_type == t))
        circuits.append(bb84_circuit((t >> 2) & 1, (t >> 1) & 1, t & 1))

    if pass_manager is not None:
        circuits = pass_manager.run(circuits)

    pubs = [(qc, None, len(idx)) for qc, idx in zip(circuits, groups)]
    result = sampler.run(pubs).result()

    bob = np.empty(n, dtype=np.uint8)
    for idx, pub_result in zip(groups, result):
        creg = next(iter(pub_result.data.values()))
        bitstrings = creg.get_bitstrings()
        if len(bitstrings) != len(idx):
            raise RuntimeError(f"expected {len(idx)} shots, got {len(bitstrings)}")
        bob[idx] = np.fromiter((int(s) for s in bitstrings), dtype=np.uint8, count=len(idx))
    return bob


def generate_raw_rounds(n: int, sampler, rng: np.random.Generator, pass_manager=None) -> RawRounds:
    a_bits, a_bases, b_bases = random_choices(n, rng)
    b_results = run_quantum(a_bits, a_bases, b_bases, sampler, pass_manager)
    return RawRounds(a_bits, a_bases, b_bases, b_results)


# --------------------------------------------------------------------------- #
# Classical post-processing (week 1: sifting + parameter estimation)
# --------------------------------------------------------------------------- #
def sift(rounds: RawRounds) -> SiftedKey:
    """Public basis reconciliation: keep only rounds where the bases agree."""
    keep = np.flatnonzero(rounds.alice_bases == rounds.bob_bases)
    return SiftedKey(rounds.alice_bits[keep], rounds.bob_results[keep], keep)


def clopper_pearson_upper(k: int, n: int, confidence: float) -> float:
    """One-sided upper confidence bound on a binomial error rate."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(confidence, k + 1, n - k))


def estimate_qber(
    sifted: SiftedKey,
    sample_fraction: float,
    rng: np.random.Generator,
    confidence: float = 0.99,
) -> ParameterEstimate:
    """Disclose a random subset of the sifted key, estimate QBER, discard the subset."""
    if not 0 < sample_fraction < 1:
        raise ValueError("sample_fraction must be in (0, 1)")
    n = len(sifted.alice)
    n_sample = max(1, int(round(sample_fraction * n)))
    perm = rng.permutation(n)
    sample, rest = np.sort(perm[:n_sample]), np.sort(perm[n_sample:])

    n_err = int(np.count_nonzero(sifted.alice[sample] != sifted.bob[sample]))
    return ParameterEstimate(
        n_sample=n_sample,
        n_errors=n_err,
        qber=n_err / n_sample,
        qber_upper=clopper_pearson_upper(n_err, n_sample, confidence),
        confidence=confidence,
        alice_key=sifted.alice[rest],
        bob_key=sifted.bob[rest],
    )
