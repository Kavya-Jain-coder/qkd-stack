"""QKD-Stack interactive demo.

    streamlit run streamlit_app.py

Every number on the page comes from the project's own pipeline (Aer simulation of the
circuits -> sifting -> parameter estimation -> Cascade -> verification -> Toeplitz PA).
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .` (e.g. Streamlit Cloud)

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # headless: the macOS GUI backend crashes outside the main thread
import matplotlib.pyplot as plt  # noqa: E402
import importlib  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402


@st.cache_resource
def _qiskit_home_thread():
    """Workaround for a crash in Qiskit 2.6 on Python 3.14: if the thread that first
    imported qiskit has exited, using qiskit from another thread segfaults (reproducible
    with bare `import qiskit`). Streamlit runs each rerun on a fresh thread, so we do the
    first import on one long-lived thread that stays alive for the app's lifetime."""
    home = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qiskit-home")
    home.submit(lambda: [importlib.import_module(m) for m in
                         ("qiskit", "qiskit_aer", "qkd.pipeline", "qkd.attacks", "qkd.backends")]).result()
    return home


_qiskit_home_thread()

from qkd.attacks import EntanglingProbe, InterceptResend, eve_information  # noqa: E402
from qkd.backends import simulator_sampler  # noqa: E402
from qkd.bb84 import generate_raw_rounds  # noqa: E402
from qkd.e91 import ALICE_ANGLES, BOB_ANGLES, CHSH_TERMS, CompromisedDevices, generate_e91_rounds  # noqa: E402
from qkd.pipeline import postprocess, postprocess_e91, postprocess_e91_finite, postprocess_finite  # noqa: E402
from qkd.security import BB84_QBER_THRESHOLD  # noqa: E402

HW_RUN = ROOT / "results" / "hardware" / "ibm_marrakesh_20261205T065627Z"
REPO = "https://github.com/Kavya-Jain-coder/qkd-stack"

st.set_page_config(page_title="QKD-Stack", layout="wide")
st.title("QKD-Stack: quantum key distribution, end to end")
st.caption(
    "BB84 and device-independent E91 with Cascade error correction, Toeplitz privacy amplification "
    f"and finite-key security, also run on IBM's 156-qubit ibm_marrakesh. [Source on GitHub]({REPO})"
)


def bits_str(a: np.ndarray, n: int = 64) -> str:
    return "".join(map(str, a[:n])) + ("…" if len(a) > n else "")


def funnel_chart(stages: list[tuple[str, int]]):
    fig, ax = plt.subplots(figsize=(6, 2.6))
    labels, vals = zip(*stages)
    colors = ["#9aa5b1"] * (len(vals) - 1) + ["#2b8a3e" if vals[-1] > 0 else "#c92a2a"]
    ax.barh(labels[::-1], vals[::-1], color=colors[::-1])
    for i, v in enumerate(vals[::-1]):
        ax.text(v, i, f" {v:,}", va="center", fontsize=9)
    ax.set_xlabel("bits")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


tab_bb84, tab_e91, tab_hw, tab_about = st.tabs(["BB84 + eavesdropper", "E91 Bell test", "IBM hardware results", "How it works"])

# --------------------------------------------------------------------------- #
with tab_bb84:
    c1, c2 = st.columns([1, 2])
    with c1:
        n = st.select_slider("Rounds (qubits sent)", [5_000, 10_000, 20_000, 50_000, 100_000], value=20_000)
        noise = st.slider("Channel noise (depolarizing p)", 0.0, 0.30, 0.04, 0.01)
        attack_kind = st.radio("Eavesdropper", ["None", "Intercept-resend", "Entangling probe"], horizontal=True)
        attack = None
        if attack_kind == "Intercept-resend":
            f = st.slider("Fraction of qubits intercepted", 0.0, 1.0, 0.3, 0.05)
            attack = InterceptResend(f)
        elif attack_kind == "Entangling probe":
            theta = st.slider("Coupling strength θ (rad)", 0.0, float(np.pi), 1.0, 0.05)
            attack = EntanglingProbe(theta)
        finite = st.toggle("Finite-key security (Tomamichel et al. 2012, ε = 1e-10)", value=True)
        run = st.button("Run BB84 session", type="primary")

    with c2:
        if run:
            rng = np.random.default_rng()
            with st.spinner("Simulating circuits and running post-processing…"):
                rounds = generate_raw_rounds(n, simulator_sampler(noise), rng, attack=attack, p_z=0.8 if finite else 0.5)
                res = postprocess_finite(rounds, rng) if finite else postprocess(rounds, rng)
            est = res.estimate
            m = st.columns(4)
            m[0].metric("QBER", f"{est.qber:.2%}", help="Measured on disclosed test bits")
            m[1].metric("Sifted bits", f"{len(res.sifted.alice):,}")
            m[2].metric("Eve's info", f"{eve_information(rounds, res.sifted):.3f}" if attack else "—",
                        help="Bits per sifted bit, from Eve's actual measurement records (before privacy amplification)")
            m[3].metric("Final secret key", f"{res.final_length:,} bits")
            if res.abort_reason:
                st.error(f"ABORT: {res.abort_reason}. Alice and Bob detected too much disturbance; no key is produced.")
            else:
                st.success(f"Secure key established. Alice's and Bob's {res.final_length:,}-bit keys are identical: "
                           f"**{res.keys_match}**")
                st.code(f"Alice: {bits_str(res.alice_final)}\nBob:   {bits_str(res.bob_final)}", language=None)
            stages = [("raw rounds", rounds.n), ("sifted", len(res.sifted.alice)),
                      ("after parameter est.", len(est.alice_key))]
            if res.cascade is not None:
                stages.append(("leaked in Cascade", res.cascade.leaked_bits))
            stages.append(("final secret key", res.final_length))
            st.pyplot(funnel_chart(stages))
            st.caption(f"Security threshold for BB84 is about {BB84_QBER_THRESHOLD:.0%} QBER. "
                       "Every error is attributed to Eve, so noise costs key even with no attacker.")
        else:
            st.info("Pick settings and press **Run BB84 session**. Try intercept-resend at 0.5: "
                    "the QBER jumps to about 12.5% and the protocol aborts.")

# --------------------------------------------------------------------------- #
with tab_e91:
    c1, c2 = st.columns([1, 2])
    with c1:
        n_e = st.select_slider("Rounds (Bell pairs)", [20_000, 50_000, 100_000, 200_000], value=100_000)
        noise_e = st.slider("Noise on each qubit (depolarizing p)", 0.0, 0.10, 0.02, 0.005)
        comp = st.slider("Rounds run on Eve's pre-programmed devices", 0.0, 1.0, 0.0, 0.05,
                         help="Classical devices outputting a shared bit Eve knows. Perfect correlations, Q = 0.")
        finite_e = st.toggle("Finite-key (collective attacks, ε = 1e-10)", value=False)
        run_e = st.button("Run E91 session", type="primary")

    with c2:
        if run_e:
            rng = np.random.default_rng()
            with st.spinner("Simulating Bell pairs and running the CHSH test…"):
                atk = CompromisedDevices(comp) if comp > 0 else None
                rounds = generate_e91_rounds(n_e, simulator_sampler(noise_e), rng, attack=atk)
                res = (postprocess_e91_finite if finite_e else postprocess_e91)(rounds, rng)
            c = res.chsh
            m = st.columns(4)
            m[0].metric("CHSH S", f"{c.s:.3f} ± {c.sigma:.3f}")
            m[1].metric("Violation", f"{c.violation_sigmas:.0f}σ" if np.isfinite(c.violation_sigmas) else "∞")
            m[2].metric("Key-round QBER", f"{res.estimate.qber:.2%}")
            m[3].metric("Final secret key", f"{res.final_length:,} bits")
            if res.abort_reason:
                st.error(f"ABORT: {res.abort_reason}")
            else:
                st.success(f"Device-independent key established ({res.final_length:,} bits, identical: {res.keys_match}). "
                           f"Eve's knowledge bounded by χ(S) = {res.eve_bound:.3f} bits per key bit.")
            fig, ax = plt.subplots(figsize=(6, 2.8))
            labels = [f"A{a}B{b}" for (a, b) in CHSH_TERMS]
            x = np.arange(4)
            ax.bar(x - 0.2, [np.cos(ALICE_ANGLES[a] - BOB_ANGLES[b]) for (a, b) in CHSH_TERMS], 0.4,
                   color="#ced4da", label="ideal quantum")
            ax.bar(x + 0.2, [c.correlators[k] for k in CHSH_TERMS], 0.4, color="#1971c2", label="measured")
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(x, labels)
            ax.set_ylabel("correlator")
            ax.legend(frameon=False, fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
            st.caption("S ≤ 2 for any classical strategy, including devices programmed by Eve; quantum mechanics "
                       "allows up to 2√2 ≈ 2.828. Slide the compromised fraction up: the QBER stays at 0, "
                       "but S falls to 2 and the key disappears.")
        else:
            st.info("Press **Run E91 session**. Then set *pre-programmed devices* to 1.0: the key rounds look "
                    "perfect (QBER 0), but the Bell test exposes Eve.")

# --------------------------------------------------------------------------- #
with tab_hw:
    summary_path = HW_RUN / "summary.json"
    if summary_path.exists():
        s = json.loads(summary_path.read_text())
        st.subheader(f"Real hardware: {s['backend']} (IBM Heron, 156 qubits)")
        m = st.columns(4)
        m[0].metric("BB84 QBER", f"{s['bb84']['qber_all_sifted']:.2%}")
        m[1].metric("BB84 finite-key secret bits", f"{s['bb84']['finite_key_session']['final_bits']:,}",
                    help="From 100,000 rounds, ε_sec = 1e-10, secure against general attacks")
        m[2].metric("CHSH S", f"{s['e91']['S']:.3f} ± {s['e91']['S_sigma']:.3f}",
                    f"{s['e91']['violation_sigmas']:.0f}σ above classical")
        m[3].metric("Intercept-resend QBER", f"{s['bb84_intercept_resend']['qber']:.2%}",
                    f"theory {s['bb84_intercept_resend']['qber_predicted_from_baseline']:.2%}", delta_color="off")
        st.image(str(HW_RUN / "hardware_summary.png"))
        st.caption("Alice and Bob are neighbouring qubits on one chip; the device noise is the channel. "
                   "'Device-independent' refers to the security analysis; a single-chip Bell test cannot close "
                   "the locality loophole.")
    else:
        st.warning("Hardware summary not found.")

# --------------------------------------------------------------------------- #
with tab_about:
    st.markdown(f"""
**Pipeline**: qubits → sifting → parameter estimation → Cascade error correction → hash verification →
Toeplitz privacy amplification → identical secret keys (or abort).

- **BB84**: prepare-and-measure. Eve's disturbance shows up as a quantum bit error rate (QBER).
- **E91 / DI-QKD**: Bell pairs; the CHSH value S bounds Eve's knowledge without trusting the devices.
- **Privacy amplification**: compresses the key so Eve's partial knowledge vanishes. For intercept-resend the
  project computes Eve's *exact* information about the final key with GF(2) linear algebra: it is 0 bits.
- **Finite-key**: rigorous key length for a finite number of rounds (BB84: general attacks; DI: collective attacks).

Full write-up, figures and tests: [{REPO}]({REPO})
""")
