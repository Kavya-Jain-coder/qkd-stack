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
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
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
    attack_labels: np.ndarray | None = None  # 0 = untouched, 1 = Eve used Z, 2 = Eve used X
    eve_results: np.ndarray | None = None    # Eve's guess of Alice's bit (valid where label > 0)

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
    key_indices: np.ndarray  # positions of the kept bits within the sifted key


# --------------------------------------------------------------------------- #
# Quantum layer
# --------------------------------------------------------------------------- #
def random_choices(n: int, rng: np.random.Generator, p_z: float = 0.5):
    """Alice's bits, Alice's bases, Bob's bases; each party picks Z with probability p_z.
    (Classical PRNG: fine for emulation; a deployment needs a certified RNG.)"""
    return (
        rng.integers(0, 2, n, dtype=np.uint8),
        (rng.random(n) >= p_z).astype(np.uint8),
        (rng.random(n) >= p_z).astype(np.uint8),
    )


def bb84_circuit(bit: int, alice_basis: int, bob_basis: int, attack=None, label: int = 0) -> QuantumCircuit:
    """Alice prepares |bit> in her basis, the qubit crosses the channel, Bob measures.

    Registers: signal qubit ``s``, Eve's ancillas ``e`` (if the attack needs them),
    classical ``bob`` and ``eve``. If ``attack`` is given and ``label > 0``, Eve
    interacts with the signal before the channel and reads out her probe at the end.
    """
    a, b = "ZX"[alice_basis], "ZX"[bob_basis]
    sig = QuantumRegister(1, "s")
    regs = [sig]
    anc = None
    if attack is not None and attack.n_ancillas:
        anc = QuantumRegister(attack.n_ancillas, "e")
        regs.append(anc)
    bob = ClassicalRegister(1, "bob")
    regs.append(bob)
    eve = None
    if attack is not None:
        eve = ClassicalRegister(1, "eve")
        regs.append(eve)
    qc = QuantumCircuit(*regs, name=f"bb84_{bit}{a}_{b}_L{label}")

    s = sig[0]
    if bit:
        qc.x(s)
    if alice_basis == X_BASIS:
        qc.h(s)
    qc.barrier()
    if attack is not None and label:
        attack.interact(qc, label - 1, s, anc, eve[0])
        qc.barrier()
    qc.id(s)  # quantum channel (noise attaches here, after Eve)
    qc.barrier()
    if bob_basis == X_BASIS:
        qc.h(s)
    qc.measure(s, bob[0])
    if attack is not None and label:
        attack.readout(qc, label - 1, anc, eve[0])
    return qc


def _bits(pub_result, name: str, expected: int) -> np.ndarray:
    bitstrings = getattr(pub_result.data, name).get_bitstrings()
    if len(bitstrings) != expected:
        raise RuntimeError(f"expected {expected} shots, got {len(bitstrings)}")
    return np.fromiter((int(x) for x in bitstrings), dtype=np.uint8, count=expected)


def run_quantum(
    alice_bits: np.ndarray,
    alice_bases: np.ndarray,
    bob_bases: np.ndarray,
    sampler,
    pass_manager=None,
    attack=None,
    attack_labels: np.ndarray | None = None,
):
    """Execute all rounds on a SamplerV2. Returns (bob_results, eve_results | None).

    Rounds are grouped by (attack label, bit, Alice basis, Bob basis): at most 24
    distinct circuits. ``pass_manager`` is required for real hardware (ISA circuits).
    """
    n = len(alice_bits)
    labels = np.zeros(n, dtype=int) if attack_labels is None else attack_labels.astype(int)
    round_type = (((labels * 2 + alice_bits) * 2 + alice_bases) * 2 + bob_bases).astype(int)

    groups, circuits = [], []
    for t in np.unique(round_type):
        groups.append(np.flatnonzero(round_type == t))
        circuits.append(bb84_circuit((t >> 2) & 1, (t >> 1) & 1, t & 1, attack, t >> 3))

    if pass_manager is not None:
        circuits = pass_manager.run(circuits)

    pubs = [(qc, None, len(idx)) for qc, idx in zip(circuits, groups)]
    result = sampler.run(pubs).result()

    bob = np.empty(n, dtype=np.uint8)
    eve = np.zeros(n, dtype=np.uint8) if attack is not None else None
    for idx, pub_result in zip(groups, result):
        bob[idx] = _bits(pub_result, "bob", len(idx))
        if eve is not None:
            eve[idx] = _bits(pub_result, "eve", len(idx))
    return bob, eve


def generate_raw_rounds(
    n: int, sampler, rng: np.random.Generator, pass_manager=None, attack=None, p_z: float = 0.5
) -> RawRounds:
    a_bits, a_bases, b_bases = random_choices(n, rng, p_z)
    labels = attack.labels(n, rng) if attack is not None else None
    b_results, e_results = run_quantum(a_bits, a_bases, b_bases, sampler, pass_manager, attack, labels)
    return RawRounds(a_bits, a_bases, b_bases, b_results, labels, e_results)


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
        key_indices=rest,
    )
