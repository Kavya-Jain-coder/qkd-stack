"""End-to-end sessions: quantum layer -> sifting -> parameter estimation ->
Cascade -> verification -> Toeplitz privacy amplification.

BB84 and E91 share the classical back end (``_distill``); they differ only in how
Eve's knowledge per key bit is bounded: h(e_ph) for BB84, chi(S) for DI-E91."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .amplification import key_length, toeplitz_hash, toeplitz_seed, verify
from .bb84 import ParameterEstimate, RawRounds, SiftedKey, estimate_qber, generate_raw_rounds, sift
from .e91 import CHSHEstimate, E91Rounds, estimate_chsh, generate_e91_rounds, key_rounds
from .reconciliation import CascadeResult, cascade
from .security import binary_entropy, di_eve_holevo


@dataclass
class SessionResult:
    rounds: RawRounds | E91Rounds = field(repr=False)
    sifted: SiftedKey = field(repr=False)
    estimate: ParameterEstimate = field(repr=False)
    cascade: CascadeResult | None = field(repr=False)
    verified: bool
    final_length: int
    pa_seed: np.ndarray | None = field(repr=False)
    alice_final: np.ndarray = field(repr=False)
    bob_final: np.ndarray = field(repr=False)
    abort_reason: str | None = None
    chsh: CHSHEstimate | None = None
    eve_bound: float | None = None  # bound on Eve's bits per key bit used for PA

    @property
    def secret_bits_per_round(self) -> float:
        return self.final_length / self.rounds.n

    @property
    def keys_match(self) -> bool:
        return bool(np.array_equal(self.alice_final, self.bob_final))


def _distill(rounds, sifted, est, rng, eve_bound, eps_sec, eps_cor, chsh=None, pre_abort=None):
    """Cascade -> verification -> privacy amplification, given Eve's per-bit bound."""
    empty = np.zeros(0, dtype=np.uint8)

    def abort(reason, casc=None, verified=False):
        return SessionResult(rounds, sifted, est, casc, verified, 0, None, empty, empty, reason, chsh, eve_bound)

    if pre_abort:
        return abort(pre_abort)
    n = len(est.alice_key)
    # Best case for error correction is the Shannon limit, leak = n h(Q). If even that
    # leaves no key, abort before disclosing anything.
    shannon_leak = int(np.ceil(n * float(binary_entropy(est.qber))))
    if key_length(n, eve_bound, shannon_leak, eps_sec, eps_cor) == 0:
        return abort("no key possible even with ideal error correction")

    casc = cascade(est.alice_key, est.bob_key, est.qber, rng)
    if not verify(est.alice_key, casc.corrected, eps_cor, rng):
        return abort("verification failed: residual errors after Cascade", casc)

    l = key_length(n, eve_bound, casc.leaked_bits, eps_sec, eps_cor)
    if l == 0:
        return abort("key length non-positive after error-correction leakage", casc, True)

    seed = toeplitz_seed(n, l, rng)
    return SessionResult(
        rounds, sifted, est, casc, True, l, seed,
        toeplitz_hash(est.alice_key, l, seed),
        toeplitz_hash(casc.corrected, l, seed),
        None, chsh, eve_bound,
    )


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
    eve = float(binary_entropy(est.qber_upper))
    return _distill(rounds, sifted, est, rng, eve, eps_sec, eps_cor)


def postprocess_e91(
    rounds: E91Rounds,
    rng: np.random.Generator,
    sample_fraction: float = 0.1,
    confidence: float = 0.99,
    eps_sec: float = 1e-10,
    eps_cor: float = 1e-15,
) -> SessionResult:
    """DI key: Eve's knowledge per key bit <= chi(S_low), S_low a lower confidence bound on S."""
    chsh = estimate_chsh(rounds)
    sifted = key_rounds(rounds)
    est = estimate_qber(sifted, sample_fraction, rng, confidence)
    s_low = chsh.lower_bound(confidence)
    pre_abort = None if s_low > 2 else f"no certified Bell violation (S_low = {s_low:.4f} <= 2)"
    return _distill(rounds, sifted, est, rng, float(di_eve_holevo(s_low)), eps_sec, eps_cor, chsh, pre_abort)


def run_e91_session(n: int, sampler, rng: np.random.Generator, pass_manager=None, attack=None, **kw) -> SessionResult:
    return postprocess_e91(generate_e91_rounds(n, sampler, rng, pass_manager, attack), rng, **kw)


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
