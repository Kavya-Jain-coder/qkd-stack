"""Week 5 figure: finite-key rates vs number of rounds, simulated sessions vs analytic.

    python scripts/finite_key_analysis.py  ->  results/finite_key.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qkd.backends import simulator_sampler
from qkd.bb84 import generate_raw_rounds
from qkd.e91 import generate_e91_rounds, werner_chsh, werner_visibility
from qkd.finite_key import bb84_finite_rate, di_finite_rate
from qkd.pipeline import postprocess_e91_finite, postprocess_finite
from qkd.security import binary_entropy, di_eve_holevo

RESULTS = Path(__file__).resolve().parents[1] / "results"
NS = np.logspace(3, 10, 50)


def main():
    rng = np.random.default_rng(41)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)

    for q, c in zip((0.01, 0.03, 0.05), ("C0", "C1", "C2")):
        ax1.semilogx(NS, [bb84_finite_rate(n, q)[0] for n in NS], color=c, label=f"Q = {q:.0%}")
        ax1.axhline(max(0, 1 - 2.16 * float(binary_entropy(q))), color=c, ls=":", lw=0.8)
        for n in (1e4, 1e5, 1e6):
            _, pz = bb84_finite_rate(n, q)
            r = postprocess_finite(generate_raw_rounds(int(n), simulator_sampler(2 * q), rng, p_z=pz), rng)
            assert r.final_length == 0 or r.keys_match
            ax1.semilogx(n, r.final_length / n, "o", ms=5, color=c)
            print(f"BB84 Q={q} N={n:.0e} p_z={pz:.3f} rate={r.final_length / n:.4f}")
    ax1.set(xlabel="rounds N", ylabel="secret bits per round", ylim=(-0.02, 0.9),
            title="BB84 finite key (general attacks, ε = 1e-10)")
    ax1.legend(frameon=False, title="lines: analytic, points: sessions\ndotted: N → ∞", fontsize=9, title_fontsize=8)

    for q, c in zip((0.0, 0.01, 0.02), ("C0", "C1", "C2")):
        v = 1 - 2 * q
        s = float(werner_chsh(v))
        ax2.semilogx(NS, [di_finite_rate(n, s, q)[0] for n in NS], color=c, label=f"Q = {q:.0%}, S = {s:.3f}")
        # N -> inf: half the rounds are key rounds (Alice uniform), EC at measured Cascade f = 1.16
        ax2.axhline(max(0.0, 0.5 * (1 - float(di_eve_holevo(s)) - 1.16 * float(binary_entropy(q)))),
                    color=c, ls=":", lw=0.8)
        p_dep = 1 - np.sqrt(v)  # per-qubit depolarizing giving visibility v
        for n in (1e5, 1e6):
            _, pk = di_finite_rate(n, s, q)
            r = postprocess_e91_finite(generate_e91_rounds(int(n), simulator_sampler(p_dep), rng, p_key=pk), rng)
            assert r.final_length == 0 or r.keys_match
            ax2.semilogx(n, r.final_length / n, "o", ms=5, color=c)
            print(f"DI Q={q} N={n:.0e} p_key={pk:.3f} S={r.chsh.s:.4f} rate={r.final_length / n:.4f}")
    ax2.set(xlabel="rounds N", ylabel="secret bits per round", ylim=(-0.02, 0.55),
            title="DI-E91 finite key (collective attacks, ε = 1e-10)")
    ax2.legend(frameon=False, fontsize=9)
    fig.savefig(RESULTS / "finite_key.png", dpi=160)
    print(f"saved {RESULTS / 'finite_key.png'}")


if __name__ == "__main__":
    main()
