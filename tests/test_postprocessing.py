import numpy as np
import pytest

from qkd.amplification import (
    eve_final_key_information,
    gf2_rank,
    parity_matrix,
    secure_key_length,
    toeplitz_hash,
    toeplitz_matrix,
    toeplitz_seed,
    verify,
)
from qkd.attacks import InterceptResend
from qkd.backends import simulator_sampler
from qkd.pipeline import intercept_resend_known_mask, run_session
from qkd.reconciliation import cascade


def _bsc(n, q, rng):
    a = rng.integers(0, 2, n, dtype=np.uint8)
    return a, a ^ (rng.random(n) < q).astype(np.uint8)


# ----------------------------- Cascade ------------------------------------ #
@pytest.mark.parametrize("q", [0.01, 0.05, 0.1])
def test_cascade_corrects_all_errors(q):
    rng = np.random.default_rng(0)
    for _ in range(5):
        a, b = _bsc(10_000, q, rng)
        res = cascade(a, b, float(np.mean(a != b)), rng)
        assert np.array_equal(res.corrected, a)


def test_cascade_leakage_near_shannon_limit():
    rng = np.random.default_rng(1)
    a, b = _bsc(20_000, 0.05, rng)
    q = float(np.mean(a != b))
    res = cascade(a, b, q, rng)
    assert 1.0 < res.efficiency(q) < 1.3
    assert res.leaked_bits == len(res.parity_queries)


def test_cascade_queries_are_alice_parities():
    """Leakage bookkeeping: every recorded query is a valid index set."""
    rng = np.random.default_rng(2)
    a, b = _bsc(2_000, 0.05, rng)
    res = cascade(a, b, 0.05, rng)
    for idx in res.parity_queries:
        assert len(idx) >= 1 and idx.min() >= 0 and idx.max() < len(a)


# --------------------------- Toeplitz / PA -------------------------------- #
@pytest.mark.parametrize("n,l", [(1, 1), (50, 7), (400, 400), (1000, 300)])
def test_toeplitz_fft_matches_matrix(n, l):
    rng = np.random.default_rng(n)
    x, seed = rng.integers(0, 2, n, dtype=np.uint8), toeplitz_seed(n, l, rng)
    assert np.array_equal(toeplitz_hash(x, l, seed), toeplitz_matrix(seed, n, l) @ x % 2)


def test_toeplitz_matrix_structure():
    seed = np.arange(7)  # n=4, l=4
    t = toeplitz_matrix(seed, 4, 4)
    for i in range(4):
        for j in range(4):
            assert t[i, j] == seed[i - j + 3] % 256  # uint8 cast


def test_verification():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 2, 5000, dtype=np.uint8)
    b = a.copy()
    assert verify(a, b, 1e-15, rng)
    b[1234] ^= 1
    assert not verify(a, b, 1e-15, rng)


def test_gf2_rank():
    assert gf2_rank(np.eye(70, dtype=np.uint8)) == 70
    m = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=np.uint8)  # row3 = row1 ^ row2
    assert gf2_rank(m) == 2
    assert gf2_rank(np.zeros((5, 5), dtype=np.uint8)) == 0


def test_secure_key_length():
    assert secure_key_length(10_000, 0.0, 0) == int(np.floor(10_000 - np.log2(2 / (1e-20 * 1e-15))))
    # With Shannon-limit EC leakage n h(Q), the 11% threshold appears.
    from qkd.security import binary_entropy
    assert secure_key_length(10_000, 0.10, int(10_000 * binary_entropy(0.10))) > 0
    assert secure_key_length(10_000, 0.12, int(10_000 * binary_entropy(0.12))) == 0
    assert secure_key_length(10_000, 0.03, 2000) < secure_key_length(10_000, 0.03, 1000)


# ----------------------------- End to end --------------------------------- #
@pytest.mark.parametrize("p", [0.0, 0.05])
def test_session_produces_identical_keys(p):
    res = run_session(20_000, simulator_sampler(p), np.random.default_rng(4))
    assert res.abort_reason is None and res.verified
    assert res.final_length > 0 and res.keys_match


def test_session_aborts_on_heavy_noise():
    res = run_session(20_000, simulator_sampler(0.4), np.random.default_rng(5))
    assert res.final_length == 0 and res.abort_reason is not None


def test_eve_knows_nothing_about_final_key_but_would_if_key_too_long():
    rng = np.random.default_rng(6)
    res = run_session(8_000, simulator_sampler(), rng, attack=InterceptResend(0.15))
    n = len(res.estimate.alice_key)
    known = intercept_resend_known_mask(res)
    parity = parity_matrix(res.cascade.parity_queries, n)
    # At the protocol's key length, Eve's exact information is zero.
    assert eve_final_key_information(known, parity, res.pa_seed, res.final_length) == 0
    # Without compression (l = n) she knows at least what she measured, minus nothing.
    seed = toeplitz_seed(n, n, rng)
    assert eve_final_key_information(known, parity, seed, n) >= known.sum()


def test_zero_error_sample_still_reconciles():
    """Regression (real hardware): a sample with 0 errors must not make Cascade use one
    giant block. Low true QBER, tiny sample -> keys must still match."""
    from qkd.bb84 import RawRounds
    from qkd.pipeline import postprocess
    rng = np.random.default_rng(7)
    n = 20_000
    bits = rng.integers(0, 2, n, dtype=np.uint8)
    flips = (rng.random(n) < 0.003).astype(np.uint8)
    rounds = RawRounds(bits, np.zeros(n, np.uint8), np.zeros(n, np.uint8), bits ^ flips)
    for trial in range(10):
        res = postprocess(rounds, np.random.default_rng(trial), sample_fraction=0.02)
        assert res.abort_reason is None, res.abort_reason
        assert res.keys_match
