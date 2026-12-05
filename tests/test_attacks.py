import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from qkd.attacks import (
    EntanglingProbe,
    InterceptResend,
    eve_information,
    intercept_resend_qber,
    min_detectable_intercept_fraction,
    mutual_information,
    optimal_individual_eve_info,
    probe_eve_info,
    probe_qber,
)
from qkd.backends import simulator_sampler
from qkd.bb84 import generate_raw_rounds, sift

N = 40_000


def _run(attack, p=0.0, seed=0):
    rounds = generate_raw_rounds(N, simulator_sampler(p), np.random.default_rng(seed), attack=attack)
    sifted = sift(rounds)
    return rounds, sifted, float(np.mean(sifted.alice != sifted.bob))


def _close(measured, expected, n, k=5):
    sigma = np.sqrt(max(expected * (1 - expected), 1e-4) / n)
    return abs(measured - expected) < k * sigma


@pytest.mark.parametrize("f,p", [(1.0, 0.0), (0.5, 0.0), (0.4, 0.1)])
def test_intercept_resend_qber(f, p):
    _, sifted, q = _run(InterceptResend(f), p)
    assert _close(q, float(intercept_resend_qber(f, p)), len(sifted.alice))


def test_intercept_resend_information():
    rounds, sifted, _ = _run(InterceptResend(1.0))
    assert eve_information(rounds, sifted) == pytest.approx(0.5, abs=0.02)


@pytest.mark.parametrize("theta", [np.pi / 3, np.pi / 2, np.pi])
def test_probe_qber_and_information(theta):
    rounds, sifted, q = _run(EntanglingProbe(theta))
    assert _close(q, float(probe_qber(theta)), len(sifted.alice))
    assert eve_information(rounds, sifted) == pytest.approx(float(probe_eve_info(theta)), abs=0.02)


def test_zero_strength_attacks_are_invisible():
    for attack in (InterceptResend(0.0), EntanglingProbe(0.0)):
        rounds, sifted, q = _run(attack)
        assert q == 0.0
        assert eve_information(rounds, sifted) == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("theta", [0.4, 1.3, 2.5])
def test_helstrom_readout_is_optimal(theta):
    """Exact statevector check: Eve's guess error equals the Helstrom bound."""
    probe = EntanglingProbe(theta)
    for bit in (0, 1):
        qc = QuantumCircuit(2)
        if bit:
            qc.x(0)
        qc.cry(theta, 0, 1)
        qc.ry(-(theta / 2 - np.pi / 2), 1)
        p_one = Statevector(qc).probabilities([1])[1]
        p_err = p_one if bit == 0 else 1 - p_one
        assert p_err == pytest.approx((1 - np.sin(theta / 2)) / 2, abs=1e-9)
    assert probe.n_ancillas == 1


def test_probe_respects_optimal_bound():
    thetas = np.linspace(0.05, np.pi, 50)
    assert np.all(probe_eve_info(thetas) <= optimal_individual_eve_info(probe_qber(thetas)) + 1e-12)


def test_mutual_information():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 2, 10_000)
    assert mutual_information(x, x) == pytest.approx(1.0, abs=1e-3)
    assert mutual_information(x, rng.integers(0, 2, 10_000)) < 1e-3


def test_detectability_monotonicity():
    f = [min_detectable_intercept_fraction(p, 10_000) for p in (0.0, 0.05, 0.1)]
    assert f[0] < f[1] < f[2]
    assert min_detectable_intercept_fraction(0.05, 100_000) < min_detectable_intercept_fraction(0.05, 1_000)
