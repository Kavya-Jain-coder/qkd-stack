import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qkd.amplification import eve_final_key_information, parity_matrix
from qkd.backends import simulator_sampler
from qkd.e91 import (
    ALICE_ANGLES,
    BOB_ANGLES,
    TSIRELSON,
    CompromisedDevices,
    compromised_chsh,
    e91_circuit,
    estimate_chsh,
    generate_e91_rounds,
    key_rounds,
    werner_chsh,
    werner_qber,
    werner_visibility,
)
from qkd.pipeline import run_e91_session
from qkd.security import di_eve_holevo, di_key_rate

N = 60_000


@pytest.mark.parametrize("a", range(len(ALICE_ANGLES)))
@pytest.mark.parametrize("b", range(len(BOB_ANGLES)))
def test_circuit_correlators_exact(a, b):
    qc = e91_circuit(a, b).remove_final_measurements(inplace=False)
    probs = Statevector(qc).probabilities_dict()
    e = sum(p * (1 if k.count("1") % 2 == 0 else -1) for k, p in probs.items())
    assert e == pytest.approx(np.cos(ALICE_ANGLES[a] - BOB_ANGLES[b]), abs=1e-12)


@pytest.mark.parametrize("p", [0.0, 0.04])
def test_chsh_and_qber_match_werner_theory(p):
    rounds = generate_e91_rounds(N, simulator_sampler(p), np.random.default_rng(0))
    chsh = estimate_chsh(rounds)
    v = werner_visibility(p)
    assert abs(chsh.s - werner_chsh(v)) < 5 * chsh.sigma
    key = key_rounds(rounds)
    q = np.mean(key.alice != key.bob)
    assert abs(q - werner_qber(v)) < 5 * np.sqrt(max(werner_qber(v), 1e-3) / len(key.alice))


def test_fully_compromised_devices_fake_perfect_key_but_no_violation():
    rounds = generate_e91_rounds(N, simulator_sampler(), np.random.default_rng(1), attack=CompromisedDevices(1.0))
    key = key_rounds(rounds)
    assert np.array_equal(key.alice, key.bob)  # Q = 0: looks perfect
    assert estimate_chsh(rounds).s == pytest.approx(2.0)  # but local: S = 2


def test_partial_compromise_lowers_s_only():
    f = 0.4
    rounds = generate_e91_rounds(N, simulator_sampler(), np.random.default_rng(2), attack=CompromisedDevices(f))
    chsh = estimate_chsh(rounds)
    assert abs(chsh.s - compromised_chsh(f)) < 5 * chsh.sigma
    key = key_rounds(rounds)
    assert np.array_equal(key.alice, key.bob)


def test_di_bounds():
    assert di_eve_holevo(TSIRELSON) == pytest.approx(0.0, abs=1e-12)
    assert di_eve_holevo(2.0) == pytest.approx(1.0)
    assert di_eve_holevo(1.5) == pytest.approx(1.0)  # no violation, no security
    assert di_key_rate(0.0, TSIRELSON) == pytest.approx(1.0)
    # Werner-state threshold ~7.1% (Acin et al. 2007)
    v = np.linspace(0.8, 1, 20001)
    r = di_key_rate(werner_qber(v), werner_chsh(v))
    assert werner_qber(v[np.argmax(r > 0)]) == pytest.approx(0.0715, abs=5e-4)


def test_e91_session_noiseless():
    res = run_e91_session(N, simulator_sampler(), np.random.default_rng(3))
    assert res.abort_reason is None and res.keys_match and res.final_length > 0


def test_e91_session_aborts_without_violation():
    res = run_e91_session(N, simulator_sampler(), np.random.default_rng(4), attack=CompromisedDevices(1.0))
    assert res.final_length == 0 and "Bell" in res.abort_reason


def test_compromised_rounds_leave_eve_nothing_after_pa():
    """Eve knows compromised key bits exactly and nothing else: exact GF(2) leakage check."""
    res = run_e91_session(N, simulator_sampler(), np.random.default_rng(5), attack=CompromisedDevices(0.3))
    assert res.final_length > 0 and res.keys_match
    raw = res.sifted.round_indices[res.estimate.key_indices]
    known = res.rounds.compromised[raw]
    n = len(res.estimate.alice_key)
    parity = parity_matrix(res.cascade.parity_queries, n)
    assert eve_final_key_information(known, parity, res.pa_seed, res.final_length) == 0
