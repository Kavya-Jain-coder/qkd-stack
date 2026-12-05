"""Analyse a saved hardware campaign (no QPU access needed).

    python scripts/hardware_analysis.py results/hardware/<run_dir>

Writes <run_dir>/summary.json and <run_dir>/hardware_summary.png.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qkd.attacks import eve_information, intercept_resend_eve_info, intercept_resend_qber
from qkd.bb84 import X_BASIS, Z_BASIS, RawRounds, sift
from qkd.e91 import ALICE_ANGLES, BOB_ANGLES, CHSH_TERMS, E91Rounds, estimate_chsh, key_rounds
from qkd.finite_key import bb84_finite_rate, di_finite_rate
from qkd.pipeline import postprocess, postprocess_e91, postprocess_e91_finite, postprocess_finite
from qkd.security import di_key_rate


def load(path: Path, cls):
    with np.load(path) as z:
        return cls(**{k: z[k] for k in z.files})


def session_dict(res) -> dict:
    d = {"final_bits": res.final_length, "keys_match": res.keys_match if res.final_length else None,
         "abort": res.abort_reason, "eve_bound_per_bit": res.eve_bound,
         "qber": res.estimate.qber, "qber_upper_or_phase_bound": res.estimate.qber_upper,
         "key_bits_before_ec": int(len(res.estimate.alice_key))}
    if res.cascade is not None:
        d["cascade_leak"] = res.cascade.leaked_bits
    return d


def min_rounds(rate_fn, grid=np.logspace(3, 11, 49)):
    for n in grid:
        if rate_fn(n) > 0:
            return float(n)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args()
    d = args.run_dir
    meta = json.loads((d / "campaign.json").read_text())
    rng = np.random.default_rng(0)
    summary = {"backend": meta["backend"], "real_hardware": meta["real_hardware"], "utc": meta["utc"]}

    # ---------------- BB84 ----------------
    bb = load(d / "bb84.npz", RawRounds)
    sk = sift(bb)
    basis = bb.alice_bases[sk.round_indices]
    breakdown = {}
    for b_name, b in (("Z", Z_BASIS), ("X", X_BASIS)):
        for bit in (0, 1):
            m = (basis == b) & (sk.alice == bit)
            breakdown[f"{b_name}{bit}"] = (float(np.mean(sk.alice[m] != sk.bob[m])), int(m.sum()))
    q_all = float(np.mean(sk.alice != sk.bob))
    asym = postprocess(bb, rng)
    fin = postprocess_finite(bb, rng)
    q_x = fin.estimate.qber
    summary["bb84"] = {
        "rounds": bb.n, "sifted": int(len(sk.alice)), "qber_all_sifted": q_all,
        "qber_by_basis_and_bit": {k: v[0] for k, v in breakdown.items()},
        "asymptotic_session": session_dict(asym), "finite_key_session": session_dict(fin),
        "finite_key_rate_per_round": fin.final_length / bb.n,
        "min_rounds_for_finite_key": min_rounds(lambda n: bb84_finite_rate(n, q_x)[0]),
    }

    # ---------------- intercept-resend ----------------
    if (d / "bb84_ir.npz").exists():
        ir = load(d / "bb84_ir.npz", RawRounds)
        sk_ir = sift(ir)
        q_ir = float(np.mean(sk_ir.alice != sk_ir.bob))
        f = float(meta["experiments"]["bb84_ir"]["params"]["attack"].split("=")[1].rstrip(")"))
        summary["bb84_intercept_resend"] = {
            "fraction": f, "qber": q_ir,
            "qber_predicted_from_baseline": float(intercept_resend_qber(f) + q_all - intercept_resend_qber(f) * 2 * q_all),
            "eve_information": eve_information(ir, sk_ir), "eve_information_theory": float(intercept_resend_eve_info(f)),
            "session": session_dict(postprocess(ir, rng)),
        }

    # ---------------- E91 ----------------
    if not (d / "e91.npz").exists():  # partial run (e.g. a cost probe): summary only, no figure
        (d / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        print(json.dumps(summary, indent=2, default=lambda o: round(float(o), 6)))
        return
    e = load(d / "e91.npz", E91Rounds)
    c = estimate_chsh(e)
    kr = key_rounds(e)
    q_e = float(np.mean(kr.alice != kr.bob))
    asym_e = postprocess_e91(e, rng)
    fin_e = postprocess_e91_finite(e, rng)
    summary["e91"] = {
        "rounds": e.n, "S": c.s, "S_sigma": c.sigma, "violation_sigmas": c.violation_sigmas,
        "correlators": {f"A{a}B{b}": v for (a, b), v in c.correlators.items()},
        "key_round_qber": q_e, "di_asymptotic_rate_per_key_bit": di_key_rate(q_e, c.s),
        "asymptotic_session": session_dict(asym_e), "finite_key_session": session_dict(fin_e),
        "min_rounds_for_finite_di_key": min_rounds(lambda n: di_finite_rate(n, c.s, q_e)[0]),
    }
    (d / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # ---------------- figure ----------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)
    tag = f"{meta['backend']} ({'hardware' if meta['real_hardware'] else 'fake-backend rehearsal'})"

    ax = axes[0]
    keys = list(breakdown)
    vals = [breakdown[k][0] * 100 for k in keys]
    errs = [100 * np.sqrt(max(v / 100 * (1 - v / 100), 1e-6) / breakdown[k][1]) for k, v in zip(keys, vals)]
    ax.bar(keys, vals, yerr=errs, color=["C0", "C0", "C1", "C1"], alpha=0.85, capsize=3)
    ax.set(ylabel="error rate (%)", title=f"BB84 errors by basis and bit\n{tag}")
    ax.text(0.02, 0.97, f"sifted QBER {q_all:.2%}\nfinite-key: {fin.final_length:,} secret bits\n"
            f"from {bb.n:,} rounds (ε_sec = 1e-10)", transform=ax.transAxes, va="top", fontsize=9)

    ax = axes[1]
    labels = [f"A{a}B{b}" for (a, b) in CHSH_TERMS]
    meas = [c.correlators[k] for k in CHSH_TERMS]
    ideal = [np.cos(ALICE_ANGLES[a] - BOB_ANGLES[b]) for (a, b) in CHSH_TERMS]
    err = [np.sqrt((1 - m**2) / c.counts[k]) for m, k in zip(meas, CHSH_TERMS)]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, ideal, 0.4, color="0.75", label="ideal |Φ⁺⟩")
    ax.bar(x + 0.2, meas, 0.4, yerr=err, color="C0", capsize=3, label="measured")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, labels)
    ax.set(ylabel="correlator E(a, b)", title=f"E91 CHSH correlators\nS = {c.s:.3f} ± {c.sigma:.3f}  "
           f"({c.violation_sigmas:.0f}σ above 2)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")

    ax = axes[2]
    ns = np.logspace(3.5, 10, 40)
    ax.semilogx(ns, [bb84_finite_rate(n, q_x)[0] for n in ns], color="C1", label=f"BB84 (optimal p_z), measured X-basis Q = {q_x:.2%}")
    ax.semilogx(ns, [di_finite_rate(n, c.s, q_e)[0] for n in ns], color="C0",
                label=f"DI-E91 (optimal settings), measured S = {c.s:.3f}, collective attacks")
    ax.semilogx([bb.n], [fin.final_length / bb.n], "o", color="C1", ms=7, label="BB84 run (finite key, p_z = 0.8)")
    ax.semilogx([e.n], [fin_e.final_length / e.n], "o", color="C0", ms=7, label="E91 run (finite key, uniform settings)")
    ax.set(xlabel="rounds N", ylabel="secret bits per round", title="Finite-key rate from measured parameters",
           ylim=(-0.02, None))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(d / "hardware_summary.png", dpi=160)

    print(json.dumps(summary, indent=2, default=lambda o: round(float(o), 6)))


if __name__ == "__main__":
    main()
