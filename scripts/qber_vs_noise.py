"""Sweep channel depolarizing strength; plot measured QBER and key rate vs theory.

    python scripts/qber_vs_noise.py   ->  results/qber_vs_noise.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qkd.backends import simulator_sampler
from qkd.bb84 import generate_raw_rounds, sift
from qkd.security import BB84_QBER_THRESHOLD, bb84_asymptotic_key_rate

N = 20_000
P_VALUES = np.linspace(0, 0.4, 17)
OUT = Path(__file__).resolve().parents[1] / "results" / "qber_vs_noise.png"


def main():
    rng = np.random.default_rng(7)
    qbers, errs = [], []
    for p in P_VALUES:
        sifted = sift(generate_raw_rounds(N, simulator_sampler(p), rng))
        q = float(np.mean(sifted.alice != sifted.bob))
        qbers.append(q)
        errs.append(np.sqrt(max(q * (1 - q), 1e-12) / len(sifted.alice)))
        print(f"p={p:.3f}  QBER={q:.4f}  rate={bb84_asymptotic_key_rate(q):.4f}")

    p_fine = np.linspace(0, 0.4, 400)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)

    ax1.plot(p_fine, p_fine / 2, color="0.5", lw=1, label="theory  Q = p/2")
    ax1.errorbar(P_VALUES, qbers, yerr=errs, fmt="o", ms=4, color="C0", label=f"simulated (N={N:,})")
    ax1.axhline(BB84_QBER_THRESHOLD, color="C3", ls="--", lw=1, label="security threshold 11%")
    ax1.set(xlabel="channel depolarizing probability p", ylabel="QBER", title="BB84 error rate")
    ax1.legend(frameon=False)

    ax2.plot(p_fine, bb84_asymptotic_key_rate(p_fine / 2), color="0.5", lw=1, label="theory")
    ax2.plot(P_VALUES, bb84_asymptotic_key_rate(np.array(qbers)), "o", ms=4, color="C0", label="simulated")
    ax2.axvline(2 * BB84_QBER_THRESHOLD, color="C3", ls="--", lw=1)
    ax2.set(xlabel="channel depolarizing probability p", ylabel="secret bits / sifted bit",
            title="Asymptotic key rate  r = 1 − 2h(Q)")
    ax2.legend(frameon=False)

    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=160)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
