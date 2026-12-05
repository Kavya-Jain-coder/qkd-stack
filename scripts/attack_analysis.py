"""Week 2 figures: attacks on BB84.

    python scripts/attack_analysis.py
      -> results/attack_detectability.png
      -> results/information_tradeoff.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from qkd.attacks import (
    EntanglingProbe,
    InterceptResend,
    eve_information,
    intercept_resend_eve_info,
    intercept_resend_qber,
    min_detectable_intercept_fraction,
    optimal_individual_eve_info,
    probe_eve_info,
    probe_qber,
)
from qkd.backends import simulator_sampler
from qkd.bb84 import generate_raw_rounds, sift
from qkd.security import BB84_QBER_THRESHOLD, binary_entropy

N = 20_000
RESULTS = Path(__file__).resolve().parents[1] / "results"
NOISE_LEVELS = [0.0, 0.05, 0.10]
COLORS = ["C0", "C1", "C2"]


def simulate(attack, p, rng):
    rounds = generate_raw_rounds(N, simulator_sampler(p), rng, attack=attack)
    sifted = sift(rounds)
    q = float(np.mean(sifted.alice != sifted.bob))
    err = np.sqrt(max(q * (1 - q), 1e-12) / len(sifted.alice))
    return q, err, eve_information(rounds, sifted)


def crossing(eve_info_fn, qber_fn, lo, hi):
    """Parameter where Eve's info equals Bob's info 1 - h(Q)."""
    return brentq(lambda x: eve_info_fn(x) - (1 - binary_entropy(qber_fn(x))), lo, hi)


def figure_detectability(rng):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    f_sim = np.linspace(0, 1, 11)
    f_fine = np.linspace(0, 1, 200)
    for p, c in zip(NOISE_LEVELS, COLORS):
        ax1.plot(f_fine, intercept_resend_qber(f_fine, p), color=c, lw=1)
        sims = [simulate(InterceptResend(f), p, rng) for f in f_sim]
        ax1.errorbar(f_sim, [s[0] for s in sims], yerr=[s[1] for s in sims], fmt="o", ms=4,
                     color=c, label=f"channel p = {p:.2f}")
        print(f"intercept-resend sweep done for p={p}")
    ax1.axhline(BB84_QBER_THRESHOLD, color="C3", ls="--", lw=1, label="BB84 threshold 11%")
    ax1.set(xlabel="fraction of qubits intercepted  f", ylabel="QBER",
            title="Intercept-resend: simulated (points) vs theory (lines)")
    ax1.legend(frameon=False, fontsize=9)

    p_axis = np.linspace(0, 0.2, 81)
    for n_s, c in zip([1_000, 10_000, 100_000], COLORS):
        f_min = [min_detectable_intercept_fraction(p, n_s) for p in p_axis]
        ax2.plot(p_axis, f_min, color=c, label=f"{n_s:,} disclosed bits")
    ax2.set(xlabel="channel depolarizing probability p", ylabel="minimum detectable f",
            title="Detection limit (1% false alarm, 99% power)", ylim=(0, None))
    ax2.legend(frameon=False, fontsize=9)
    fig.savefig(RESULTS / "attack_detectability.png", dpi=160)


def figure_information(rng):
    fig, ax = plt.subplots(figsize=(6.8, 4.6), constrained_layout=True)
    q = np.linspace(0, 0.25, 300)
    ax.plot(q, 1 - binary_entropy(q), color="k", lw=1.5, label=r"Bob  $I_{AB} = 1 - h(Q)$")
    ax.plot(q, optimal_individual_eve_info(q), color="0.5", ls=":", lw=1.5,
            label="Eve, optimal individual attack (bound)")

    f = np.linspace(0, 1, 200)
    ax.plot(intercept_resend_qber(f), intercept_resend_eve_info(f), color="C1", lw=1)
    th = np.linspace(0, np.pi, 200)
    ax.plot(probe_qber(th), probe_eve_info(th), color="C0", lw=1)

    ir = [simulate(InterceptResend(x), 0.0, rng) for x in np.linspace(0.1, 1, 10)]
    ax.plot([s[0] for s in ir], [s[2] for s in ir], "s", ms=4, color="C1", label="Eve, intercept-resend")
    pr = [simulate(EntanglingProbe(x), 0.0, rng) for x in np.linspace(0.3, np.pi, 10)]
    ax.plot([s[0] for s in pr], [s[2] for s in pr], "o", ms=4, color="C0", label="Eve, entangling probe")

    q_ir = float(intercept_resend_qber(crossing(intercept_resend_eve_info, intercept_resend_qber, 0.01, 1)))
    q_pr = float(probe_qber(crossing(probe_eve_info, probe_qber, 0.01, np.pi)))
    q_opt = brentq(lambda x: optimal_individual_eve_info(x) - (1 - binary_entropy(x)), 0.01, 0.25)
    for qx, c, y in ((q_opt, "0.5", 0.08), (q_pr, "C0", 0.04), (q_ir, "C1", 0.08)):
        ax.axvline(qx, color=c, ls="--", lw=0.8)
        ax.text(qx + 0.002, y, f"{qx:.1%}", color=c, fontsize=8)
    print(f"I_AB = I_AE crossings: intercept-resend Q={q_ir:.4f}, probe Q={q_pr:.4f}, optimal Q={q_opt:.4f}")

    ax.set(xlabel="QBER", ylabel="bits per sifted bit", xlim=(0, 0.25), ylim=(0, 1.02),
           title="Information trade-off (one-way key possible while Bob > Eve)")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.savefig(RESULTS / "information_tradeoff.png", dpi=160)


def main():
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(11)
    figure_detectability(rng)
    figure_information(rng)
    print(f"saved figures to {RESULTS}")


if __name__ == "__main__":
    main()
