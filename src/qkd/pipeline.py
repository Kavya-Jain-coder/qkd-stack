"""End-to-end sessions: quantum layer -> sifting -> parameter estimation ->
Cascade -> verification -> Toeplitz privacy amplification.

BB84 and E91 share the classical back end (``_distill``); they differ only in how
Eve's knowledge per key bit is bounded: h(e_ph) for BB84, chi(S) for DI-E91."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .amplification import key_length, toeplitz_hash, toeplitz_seed, verify
from .bb84 import (
    X_BASIS,
    Z_BASIS,
    ParameterEstimate,
    RawRounds,
    SiftedKey,
    clopper_pearson_upper,
    estimate_qber,
    generate_raw_rounds,
    sift,
)
from .e91 import CHSHEstimate, E91Rounds, estimate_chsh, generate_e91_rounds, key_rounds
from .reconciliation import CascadeResult, cascade
from .finite_key import bb84_finite_key_length, bb84_mu, di_finite_key_length, hoeffding_chsh_lower, split_eps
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


def cascade_block_qber(est: ParameterEstimate) -> float:
    """Error rate used only to size Cascade's blocks: the Laplace estimate (k+1)/(n+2).

    The raw sample estimate can be exactly 0 when the true QBER is small (found on
    ibm_marrakesh: 0 errors in a 673-bit sample at Q ~ 0.3%). Cascade then uses a single
    block spanning the whole key and cannot see an even number of errors; verification
    catches it, but the session is lost. The Laplace estimate is never 0 and converges
    to the observed rate for large samples."""
    return (est.n_errors + 1) / (est.n_sample + 2)


def _distill(rounds, sifted, est, rng, length_fn, eps_cor, chsh=None, pre_abort=None, eve_bound=None):
    """Cascade -> verification -> privacy amplification.

    ``length_fn(leak_ec) -> int`` is the protocol's secure key length given the
    error-correction leakage; it encodes the security proof (asymptotic or finite-key)."""
    empty = np.zeros(0, dtype=np.uint8)

    def abort(reason, casc=None, verified=False):
        return SessionResult(rounds, sifted, est, casc, verified, 0, None, empty, empty, reason, chsh, eve_bound)

    if pre_abort:
        return abort(pre_abort)
    n = len(est.alice_key)
    # Best case for error correction is the Shannon limit, leak = n h(Q). If even that
    # leaves no key, abort before disclosing anything.
    shannon_leak = int(np.ceil(n * float(binary_entropy(est.qber))))
    if length_fn(shannon_leak) == 0:
        return abort("no key possible even with ideal error correction")

    casc = cascade(est.alice_key, est.bob_key, cascade_block_qber(est), rng)
    if not verify(est.alice_key, casc.corrected, eps_cor, rng):
        return abort("verification failed: residual errors after Cascade", casc)

    l = length_fn(casc.leaked_bits)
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
    n = len(est.alice_key)
    return _distill(rounds, sifted, est, rng, lambda leak: key_length(n, eve, leak, eps_sec, eps_cor),
                    eps_cor, eve_bound=eve)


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
    eve = float(di_eve_holevo(s_low))
    n = len(est.alice_key)
    return _distill(rounds, sifted, est, rng, lambda leak: key_length(n, eve, leak, eps_sec, eps_cor),
                    eps_cor, chsh, pre_abort, eve)


def postprocess_finite(
    rounds: RawRounds,
    rng: np.random.Generator,
    q_tol: float | None = None,
    eps_sec: float = 1e-10,
    eps_cor: float = 1e-15,
) -> SessionResult:
    """Finite-key BB84 (Tomamichel et al. 2012): key from Z-basis sifted rounds, phase
    error estimated from all X-basis sifted rounds (disclosed).

    ``q_tol`` is the protocol's pre-agreed error tolerance: abort if the observed X error
    rate exceeds it. None uses the observed rate (equivalent to choosing Q_tol equal to the
    channel's expected QBER), which is the usual convention in key-rate studies."""
    sifted = sift(rounds)
    basis = rounds.alice_bases[sifted.round_indices]
    z, x = np.flatnonzero(basis == Z_BASIS), np.flatnonzero(basis == X_BASIS)
    k = len(x)
    n_err = int(np.count_nonzero(sifted.alice[x] != sifted.bob[x]))
    q_obs = n_err / k if k else 1.0
    tol = q_obs if q_tol is None else q_tol
    n = len(z)
    mu = bb84_mu(n, k, eps_sec)
    est = ParameterEstimate(k, n_err, q_obs, min(1.0, tol + mu), 1 - eps_sec,
                            sifted.alice[z], sifted.bob[z], z)
    pre_abort = None
    if k == 0 or n == 0:
        pre_abort = "no test or key rounds"
    elif q_obs > tol:
        pre_abort = f"observed X-basis error {q_obs:.4f} exceeds tolerance {tol:.4f}"
    return _distill(rounds, sifted, est, rng,
                    lambda leak: bb84_finite_key_length(n, k, tol, leak, eps_sec, eps_cor),
                    eps_cor, pre_abort=pre_abort, eve_bound=float(binary_entropy(min(0.5, tol + mu))))


def postprocess_e91_finite(
    rounds: E91Rounds,
    rng: np.random.Generator,
    sample_fraction: float = 0.02,
    eps_sec: float = 1e-10,
    eps_cor: float = 1e-15,
) -> SessionResult:
    """Finite-key DI-E91 against collective attacks: Hoeffding bound on S, quantum AEP.
    A small disclosed sample of key rounds only sets Cascade's block size."""
    chsh = estimate_chsh(rounds)
    sifted = key_rounds(rounds)
    est = estimate_qber(sifted, sample_fraction, rng, 0.99)
    s_low = hoeffding_chsh_lower(chsh.s, chsh.counts, split_eps(eps_sec)["pe"])
    pre_abort = None if s_low > 2 else f"no certified Bell violation (Hoeffding S_low = {s_low:.4f} <= 2)"
    n = len(est.alice_key)
    return _distill(rounds, sifted, est, rng,
                    lambda leak: di_finite_key_length(n, s_low, leak, eps_sec, eps_cor),
                    eps_cor, chsh, pre_abort, float(di_eve_holevo(s_low)))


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
