"""Week 4 figures: E91 / device-independent QKD.

    python scripts/e91_analysis.py
      -> results/e91_noise.png
      -> results/e91_device_attack.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qkd.backends import simulator_sampler
from qkd.e91 import (
    TSIRELSON,
    CompromisedDevices,
    compromised_chsh,
    werner_chsh,
    werner_qber,
    werner_visibility,
)
from qkd.pipeline import run_e91_session
from qkd.security import BB84_QBER_THRESHOLD, bb84_asymptotic_key_rate, di_key_rate

N = 100_000
RESULTS = Path(__file__).resolve().parents[1] / "results"


def figure_noise(rng):
    ps = np.linspace(0, 0.09, 10)
    rows = []
    for p in ps:
        r = run_e91_session(N, simulator_sampler(p), rng)
        q = float(np.mean(r.estimate.alice_key != r.estimate.bob_key))
        rows.append((r.chsh.s, r.chsh.sigma, q, r.final_length / max(len(r.estimate.alice_key), 1)))
        print(f"p={p:.3f}  S={r.chsh.s:.4f}±{r.chsh.sigma:.4f}  Q={q:.4f}  "
              f"final/key-bit={rows[-1][3]:.3f}  {r.abort_reason or 'ok'}")
    rows = np.array(rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    pf = np.linspace(0, 0.09, 200)
    ax1.plot(pf, werner_chsh(werner_visibility(pf)), color="0.5", lw=1, label=r"theory  $2\sqrt{2}(1-p)^2$")
    ax1.errorbar(ps, rows[:, 0], yerr=rows[:, 1], fmt="o", ms=4, color="C0", label=f"simulated (N = {N:,})")
    ax1.axhline(TSIRELSON, color="C2", ls=":", lw=1, label=r"Tsirelson $2\sqrt{2}$")
    ax1.axhline(2, color="C3", ls="--", lw=1, label="classical bound 2")
    ax1.set(xlabel="depolarizing probability p (each qubit)", ylabel="CHSH value S",
            title="Bell violation under noise")
    ax1.legend(frameon=False, fontsize=9)

    qf = np.linspace(0, 0.13, 400)
    v = 1 - 2 * qf
    ax2.plot(qf, di_key_rate(qf, werner_chsh(v)), color="C0", lw=1.2, label="DI (asymptotic, Werner state)")
    ax2.plot(qf, bb84_asymptotic_key_rate(qf), color="C1", lw=1.2, label="BB84, trusted devices")
    ax2.plot(rows[:, 2], rows[:, 3], "o", ms=4, color="C0", label="E91 sessions: final key / key round")
    ax2.axvline(0.0715, color="C0", ls="--", lw=0.8)
    ax2.axvline(BB84_QBER_THRESHOLD, color="C1", ls="--", lw=0.8)
    ax2.text(0.0725, 0.5, "7.1%", color="C0", fontsize=8)
    ax2.text(BB84_QBER_THRESHOLD + 0.001, 0.5, "11%", color="C1", fontsize=8)
    ax2.set(xlabel="QBER", ylabel="secret bits per key bit", title="Price of device independence")
    ax2.legend(frameon=False, fontsize=9, loc="upper right")
    fig.savefig(RESULTS / "e91_noise.png", dpi=160)


def figure_device_attack(rng):
    fs = np.linspace(0, 1, 11)
    rows = []
    for f in fs:
        r = run_e91_session(N, simulator_sampler(), rng, attack=CompromisedDevices(f))
        q = float(np.mean(r.estimate.alice_key != r.estimate.bob_key))
        rows.append((r.chsh.s, r.chsh.sigma, q, r.final_length / max(len(r.estimate.alice_key), 1)))
        print(f"f={f:.1f}  S={r.chsh.s:.4f}  Q={q:.4f}  final/key-bit={rows[-1][3]:.3f}  {r.abort_reason or 'ok'}")
    rows = np.array(rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    ff = np.linspace(0, 1, 200)
    ax1.plot(ff, compromised_chsh(ff), color="0.5", lw=1, label=r"theory  $(1-f)\,2\sqrt{2} + 2f$")
    ax1.errorbar(fs, rows[:, 0], yerr=rows[:, 1], fmt="o", ms=4, color="C0", label="CHSH value S")
    ax1.axhline(2, color="C3", ls="--", lw=1, label="classical bound 2")
    ax1.set(xlabel="fraction of rounds under Eve's pre-programmed devices  f", ylabel="CHSH value S",
            title="Only the Bell test sees Eve")
    ax1.text(0.98, 0.97, f"key-round QBER: max {rows[:, 2].max():.4f} over all f\n"
             "(Eve's devices fake perfect correlations)", transform=ax1.transAxes,
             ha="right", va="top", fontsize=9, color="C1")
    ax1.legend(frameon=False, fontsize=9, loc="lower left")

    ax2.plot(ff, np.ones_like(ff), color="C1", lw=1.2, label="trusted-device analysis (Q = 0): rate 1")
    ax2.plot(ff, 1 - ff, color="k", ls=":", lw=1.2, label="truly secret fraction  1 − f")
    ax2.plot(ff, di_key_rate(0.0, compromised_chsh(ff)), color="C0", lw=1.2, label="DI bound  1 − χ(S)")
    ax2.plot(fs, rows[:, 3], "o", ms=4, color="C0", label="E91 sessions (finite, Cascade + PA)")
    ax2.set(xlabel="fraction of rounds under Eve's pre-programmed devices  f",
            ylabel="secret bits per key bit", ylim=(-0.02, 1.08), title="DI bound stays below the truth")
    ax2.legend(frameon=False, fontsize=9, loc="lower left")
    fig.savefig(RESULTS / "e91_device_attack.png", dpi=160)


def main():
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(31)
    figure_noise(rng)
    figure_device_attack(rng)
    print(f"saved figures to {RESULTS}")


if __name__ == "__main__":
    main()
