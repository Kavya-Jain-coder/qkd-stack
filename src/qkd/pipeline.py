"""End-to-end BB84 session: quantum layer -> sifting -> parameter estimation ->
Cascade -> verification -> Toeplitz privacy amplification."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .amplification import secure_key_length, toeplitz_hash, toeplitz_seed, verify
from .bb84 import ParameterEstimate, RawRounds, SiftedKey, estimate_qber, generate_raw_rounds, sift
from .reconciliation import CascadeResult, cascade
from .security import binary_entropy


@dataclass
class SessionResult:
    rounds: RawRounds = field(repr=False)
    sifted: SiftedKey = field(repr=False)
    estimate: ParameterEstimate = field(repr=False)
    cascade: CascadeResult | None = field(repr=False)
    verified: bool
    final_length: int
    pa_seed: np.ndarray | None = field(repr=False)
    alice_final: np.ndarray = field(repr=False)
    bob_final: np.ndarray = field(repr=False)
    abort_reason: str | None = None

    @property
    def secret_bits_per_round(self) -> float:
        return self.final_length / self.rounds.n

    @property
    def keys_match(self) -> bool:
        return bool(np.array_equal(self.alice_final, self.bob_final))


def postprocess(
    rounds: RawRounds,
    rng: np.random.Generator,
    sample_fraction: float = 0.1,
    confidence: float = 0.99,
    eps_sec: float = 1e-10,
    eps_cor: float = 1e-15,
) -> SessionResult:
    sifted = sift(rounds)
    est = estimate_qber(sifted, sample_fraction, rng, confidence)
    empty = np.zeros(0, dtype=np.uint8)

    def abort(reason, casc=None, verified=False):
        return SessionResult(rounds, sifted, est, casc, verified, 0, None, empty, empty, reason)

    n = len(est.alice_key)
    # Best case for error correction is the Shannon limit, leak = n h(Q). If even that
    # leaves no key, abort before disclosing anything.
    shannon_leak = int(np.ceil(n * float(binary_entropy(est.qber))))
    if secure_key_length(n, est.qber_upper, shannon_leak, eps_sec, eps_cor) == 0:
        return abort("QBER too high: no key possible even with ideal error correction")

    casc = cascade(est.alice_key, est.bob_key, est.qber, rng)
    if not verify(est.alice_key, casc.corrected, eps_cor, rng):
        return abort("verification failed: residual errors after Cascade", casc)

    l = secure_key_length(n, est.qber_upper, casc.leaked_bits, eps_sec, eps_cor)
    if l == 0:
        return abort("key length non-positive after error-correction leakage", casc, True)

    seed = toeplitz_seed(n, l, rng)
    return SessionResult(
        rounds, sifted, est, casc, True, l, seed,
        toeplitz_hash(est.alice_key, l, seed),
        toeplitz_hash(casc.corrected, l, seed),
    )


def run_session(n: int, sampler, rng: np.random.Generator, pass_manager=None, attack=None, **kw) -> SessionResult:
    return postprocess(generate_raw_rounds(n, sampler, rng, pass_manager, attack), rng, **kw)


def intercept_resend_known_mask(result: SessionResult) -> np.ndarray:
    """Key bits an intercept-resend Eve knows exactly: she intercepted the round and her
    basis matched Alice's. On all other key bits she has no information."""
    rounds = result.rounds
    if rounds.attack_labels is None:
        return np.zeros(len(result.estimate.alice_key), dtype=bool)
    raw = result.sifted.round_indices[result.estimate.key_indices]
    eb = rounds.attack_labels[raw].astype(int) - 1
    known = (eb >= 0) & (eb == rounds.alice_bases[raw])
    if not np.array_equal(rounds.eve_results[raw][known], rounds.alice_bits[raw][known]):
        raise RuntimeError("Eve's matched-basis results disagree with Alice: not an erasure-type Eve")
    return known
