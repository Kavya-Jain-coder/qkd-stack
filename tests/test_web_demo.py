"""Cross-check the browser engine (docs/qkd.js) against the Python package and theory.

The static demo re-implements the protocols in JavaScript; this keeps the two
implementations from drifting apart. Skipped if Node.js is not installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import beta

from qkd.amplification import key_length, toeplitz_hash
from qkd.attacks import intercept_resend_eve_info, intercept_resend_qber, probe_eve_info, probe_qber
from qkd.backends import simulator_sampler
from qkd.bb84 import generate_raw_rounds
from qkd.e91 import compromised_chsh, werner_chsh, werner_visibility
from qkd.finite_key import bb84_finite_key_length, di_finite_key_length, hoeffding_chsh_lower
from qkd.pipeline import postprocess_finite
from qkd.security import di_eve_holevo

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


@pytest.fixture(scope="module")
def js():
    out = subprocess.run(["node", str(ROOT / "tests" / "web" / "engine_check.mjs")],
                         capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(out.stdout)


def test_clopper_pearson_matches_scipy(js):
    for c in js["clopper"]:
        expected = 1.0 if c["k"] >= c["n"] else beta.ppf(0.99, c["k"] + 1, c["n"] - c["k"])
        assert c["u"] == pytest.approx(expected, abs=1e-9)


def test_toeplitz_hash_bit_identical_to_python(js):
    for t in js["toeplitz"]:
        y = toeplitz_hash(np.array(t["x"], np.uint8), t["l"], np.array(t["seed"], np.uint8))
        assert y.tolist() == t["y"]


def test_key_length_formulas_match_python(js):
    L = js["lengths"]
    assert L["key_length"] == key_length(10000, 0.2, 1500)
    assert L["bb84_finite"] == bb84_finite_key_length(64000, 4000, 0.01, 6000)
    assert L["di_finite"] == di_finite_key_length(500000, 2.7, 40000)
    assert L["hoeffding"] == pytest.approx(
        hoeffding_chsh_lower(2.75, {0: 20000, 1: 21000, 2: 19000, 3: 20500}, 2.5e-11))
    for s, chi in zip([2.0, 2.4, 2.6, 2.8, 2 * np.sqrt(2)], L["chi"]):
        assert chi == pytest.approx(float(di_eve_holevo(s)), abs=1e-12)


def test_cascade_port(js):
    for c in js["cascade"]:
        assert c["residual"] == 0
        h = -c["q"] * np.log2(c["q"]) - (1 - c["q"]) * np.log2(1 - c["q"])
        assert 1.0 < c["leaked"] / (c["n"] * h) < 1.3


def _close(meas, exp, n, k=5):
    return abs(meas - exp) < k * np.sqrt(max(exp * (1 - exp), 1e-4) / n)


def test_born_rule_sampling_matches_theory(js):
    s = js["sim"]
    for p in (0, 0.1):
        q, n = s[f"depol_{p:g}"]
        assert _close(q, p / 2, n)
    for f in (0.5, 1.0):
        q, n, info = s[f"ir_{f:g}"]
        assert _close(q, float(intercept_resend_qber(f)), n)
        assert info == pytest.approx(float(intercept_resend_eve_info(f)), abs=0.01)
    for key, (q, n, info, th) in ((k, v) for k, v in s.items() if k.startswith("probe_")):
        assert _close(q, float(probe_qber(th)), n)
        assert info == pytest.approx(float(probe_eve_info(th)), abs=0.01)
    for key, (S, sigma, p, c) in ((k, v) for k, v in s.items() if k.startswith("e91_")):
        expected = float(compromised_chsh(c)) if c else float(werner_chsh(werner_visibility(p)))
        if c == 1:
            assert S == pytest.approx(2.0)
        else:
            assert abs(S - expected) < 5 * sigma


def test_sessions_behave_like_python(js):
    ss = js["sessions"]
    for k in ("bb84_finite_p006", "bb84_asym_p006", "e91_p002"):
        assert ss[k]["abort"] is None and ss[k]["keysMatch"] is True and ss[k]["final"] > 0
    assert ss["bb84_ir05"]["final"] == 0 and ss["bb84_ir05"]["abort"]
    assert ss["e91_comp1"]["final"] == 0 and "Bell" in ss["e91_comp1"]["abort"]
    # Same protocol and parameters through the Python package (Aer): rates agree.
    rng = np.random.default_rng(0)
    py = postprocess_finite(generate_raw_rounds(100_000, simulator_sampler(0.06), rng, p_z=0.8), rng)
    assert ss["bb84_finite_p006"]["final"] / 1e5 == pytest.approx(py.final_length / 1e5, abs=0.02)
