import numpy as np
import pytest

from qkd.backends import simulator_sampler
from qkd.bb84 import (
    clopper_pearson_upper,
    estimate_qber,
    generate_raw_rounds,
    run_quantum,
    sift,
)
from qkd.security import BB84_QBER_THRESHOLD, bb84_asymptotic_key_rate, binary_entropy


def test_matching_bases_are_deterministic_when_noiseless():
    bits = np.array([0, 1, 0, 1], dtype=np.uint8)
    bases = np.array([0, 0, 1, 1], dtype=np.uint8)
    bob, _ = run_quantum(bits, bases, bases, simulator_sampler())
    assert np.array_equal(bob, bits)


def test_mismatched_bases_are_uniformly_random():
    n = 20_000
    bits = np.zeros(n, dtype=np.uint8)
    bob, _ = run_quantum(bits, np.zeros(n, np.uint8), np.ones(n, np.uint8), simulator_sampler())
    assert abs(bob.mean() - 0.5) < 4 * 0.5 / np.sqrt(n)


def test_noiseless_protocol_has_zero_qber_and_half_sifting():
    n = 10_000
    rng = np.random.default_rng(3)
    rounds = generate_raw_rounds(n, simulator_sampler(), rng)
    sifted = sift(rounds)
    assert abs(len(sifted.alice) / n - 0.5) < 4 * 0.5 / np.sqrt(n)
    assert np.array_equal(sifted.alice, sifted.bob)


@pytest.mark.parametrize("p", [0.05, 0.2])
def test_depolarizing_channel_gives_qber_p_over_2(p):
    n = 40_000
    rng = np.random.default_rng(4)
    rounds = generate_raw_rounds(n, simulator_sampler(depolarizing_p=p), rng)
    sifted = sift(rounds)
    q = np.mean(sifted.alice != sifted.bob)
    sigma = np.sqrt(p / 2 * (1 - p / 2) / len(sifted.alice))
    assert abs(q - p / 2) < 5 * sigma


def test_parameter_estimation_partitions_key():
    rng = np.random.default_rng(5)
    rounds = generate_raw_rounds(4_000, simulator_sampler(depolarizing_p=0.1), rng)
    sifted = sift(rounds)
    est = estimate_qber(sifted, 0.25, rng)
    assert est.n_sample + len(est.alice_key) == len(sifted.alice)
    assert est.qber <= est.qber_upper <= 1


def test_clopper_pearson():
    assert clopper_pearson_upper(0, 0, 0.99) == 1.0
    # k = 0: closed form 1 - (1 - c)^(1/n)
    assert clopper_pearson_upper(0, 100, 0.99) == pytest.approx(1 - 0.01 ** (1 / 100))


def test_key_rate():
    assert binary_entropy(0.5) == pytest.approx(1.0)
    assert bb84_asymptotic_key_rate(0.0) == pytest.approx(1.0)
    assert bb84_asymptotic_key_rate(BB84_QBER_THRESHOLD) == pytest.approx(0.0, abs=1e-5)
    assert bb84_asymptotic_key_rate(0.2) == 0.0
