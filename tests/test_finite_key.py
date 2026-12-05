import numpy as np
import pytest

from qkd.backends import simulator_sampler
from qkd.bb84 import generate_raw_rounds, sift
from qkd.e91 import generate_e91_rounds, werner_chsh, werner_visibility
from qkd.finite_key import (
    aep_penalty,
    bb84_finite_key_length,
    bb84_finite_rate,
    bb84_mu,
    di_finite_key_length,
    di_finite_rate,
    hoeffding_chsh_lower,
)
from qkd.hardware import ChunkingSampler
from qkd.pipeline import postprocess_e91_finite, postprocess_finite
from qkd.security import BB84_QBER_THRESHOLD, TSIRELSON_BOUND, binary_entropy, bb84_asymptotic_key_rate


# ----------------------------- BB84 bounds -------------------------------- #
def test_mu_formula_and_scaling():
    n, k, eps = 10_000, 2_000, 1e-10
    expected = np.sqrt((n + k) / (n * k) * (k + 1) / k * np.log(2 / eps))
    assert bb84_mu(n, k, eps) == pytest.approx(expected)
    assert bb84_mu(4 * n, 4 * k, eps) == pytest.approx(expected / 2, rel=1e-3)  # ~1/sqrt(N)


def test_finite_length_approaches_asymptotic():
    q = 0.02
    n, k = 10**12, 10**10
    l = bb84_finite_key_length(n, k, q, n * float(binary_entropy(q)))
    assert l / n == pytest.approx(float(bb84_asymptotic_key_rate(q)), abs=2e-3)


def test_finite_rate_monotone_in_n_and_zero_above_threshold():
    rates = [bb84_finite_rate(n, 0.03)[0] for n in (1e4, 1e5, 1e6, 1e7)]
    assert all(a < b for a, b in zip(rates, rates[1:]))
    assert bb84_finite_rate(1e9, BB84_QBER_THRESHOLD + 0.005, f_ec=1.0)[0] == 0.0


# ------------------------------ DI bounds --------------------------------- #
def test_hoeffding_bound():
    counts = {i: 10_000 for i in range(4)}
    eps = 1e-10
    expected = 2.8 - 4 * np.sqrt(2 * np.log(4 / eps) / 10_000)
    assert hoeffding_chsh_lower(2.8, counts, eps) == pytest.approx(expected)


def test_di_length_needs_violation_and_scales():
    assert di_finite_key_length(10**6, 2.0, 0) == 0
    assert di_finite_key_length(10**6, 1.9, 0) == 0
    small = di_finite_key_length(10**4, TSIRELSON_BOUND, 0) / 10**4
    large = di_finite_key_length(10**8, TSIRELSON_BOUND, 0) / 10**8
    assert small < large <= 1
    assert aep_penalty(4 * 10**6, 1e-10) == pytest.approx(2 * aep_penalty(10**6, 1e-10))


def test_di_needs_many_more_rounds_than_bb84():
    q = 0.01
    s = float(werner_chsh(1 - 2 * q))
    assert bb84_finite_rate(3e4, q)[0] > 0
    assert di_finite_rate(3e4, s, q)[0] == 0


# --------------------------- finite sessions ------------------------------ #
def test_bb84_finite_session_matches_analytic():
    rng = np.random.default_rng(0)
    n, q = 200_000, 0.02
    rate, pz = bb84_finite_rate(n, q)
    res = postprocess_finite(generate_raw_rounds(n, simulator_sampler(2 * q), rng, p_z=pz), rng)
    assert res.keys_match and res.final_length > 0
    assert res.final_length / n == pytest.approx(rate, abs=0.03)


def test_bb84_finite_session_respects_tolerance():
    rng = np.random.default_rng(1)
    res = postprocess_finite(generate_raw_rounds(50_000, simulator_sampler(0.1), rng, p_z=0.7), rng, q_tol=0.01)
    assert res.final_length == 0 and "tolerance" in res.abort_reason


def test_di_finite_session():
    rng = np.random.default_rng(2)
    res = postprocess_e91_finite(generate_e91_rounds(1_000_000, simulator_sampler(), rng, p_key=0.85), rng)
    assert res.keys_match and res.final_length > 0


def test_biased_basis_choice():
    rounds = generate_raw_rounds(40_000, simulator_sampler(), np.random.default_rng(3), p_z=0.9)
    assert np.mean(rounds.alice_bases == 0) == pytest.approx(0.9, abs=0.01)
    assert len(sift(rounds).alice) / rounds.n == pytest.approx(0.82, abs=0.01)


# --------------------------- chunking sampler ----------------------------- #
class _EqualShotsOnly:
    """Mimics IBM Runtime: rejects jobs whose PUBs have different shot counts."""

    def __init__(self):
        self.inner = simulator_sampler()

    def run(self, pubs):
        if len({p[2] for p in pubs}) != 1:
            raise ValueError("All pubs must have the same number of shots")
        return self.inner.run(pubs)


def test_chunking_sampler_handles_unequal_shots_and_limits():
    s = ChunkingSampler(_EqualShotsOnly(), max_shots=700)
    rounds = generate_raw_rounds(10_000, s, np.random.default_rng(4), p_z=0.8)
    sk = sift(rounds)
    assert len(rounds.bob_results) == 10_000
    assert np.array_equal(sk.alice, sk.bob)  # noiseless: results still map to the right rounds
    assert s.shots_requested == 10_000 and s.shots_executed >= 10_000
    assert s.shots_executed / s.shots_requested < 1.1
