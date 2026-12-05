"""Week 3 figures: error correction, privacy amplification, end-to-end key yield.

    python scripts/postprocessing_analysis.py
      -> results/cascade_performance.png
      -> results/privacy_amplification.png
      -> results/pipeline_vs_noise.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qkd.amplification import eve_final_key_information, parity_matrix, toeplitz_seed
from qkd.attacks import InterceptResend
from qkd.backends import simulator_sampler
from qkd.pipeline import intercept_resend_known_mask, run_session
from qkd.reconciliation import cascade
from qkd.security import BB84_QBER_THRESHOLD, bb84_asymptotic_key_rate, binary_entropy

RESULTS = Path(__file__).resolve().parents[1] / "results"


def figure_cascade(rng):
    qs = np.array([0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11])
    n, trials = 10_000, 20
    eff_mean, eff_std, residual = [], [], []
    for q in qs:
        effs, fails = [], 0
        for _ in range(trials):
            a = rng.integers(0, 2, n, dtype=np.uint8)
            b = a ^ (rng.random(n) < q).astype(np.uint8)
            q_true = float(np.mean(a != b))
            res = cascade(a, b, q_true, rng)
            effs.append(res.efficiency(q_true))
            fails += not np.array_equal(res.corrected, a)
        eff_mean.append(np.mean(effs))
        eff_std.append(np.std(effs))
        residual.append(fails / trials)
        print(f"Q={q:.3f}  f={eff_mean[-1]:.3f}±{eff_std[-1]:.3f}  frames with residual errors={fails}/{trials}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    ax1.errorbar(qs, eff_mean, yerr=eff_std, fmt="o-", ms=4, color="C0", label="Cascade, 4 passes")
    ax1.axhline(1.0, color="0.5", lw=1, ls="--", label="Shannon limit f = 1")
    ax1.set(xlabel="QBER", ylabel="efficiency  f = leak / n·h(Q)", ylim=(0.95, 1.35),
            title=f"Cascade leakage (n = {n:,}, {trials} frames per point)")
    ax1.legend(frameon=False)

    qf = np.linspace(1e-4, 0.13, 400)
    ax2.plot(qf, bb84_asymptotic_key_rate(qf), color="0.5", lw=1, label="ideal EC  1 − 2h(Q)")
    f_interp = np.interp(qf, qs, eff_mean)
    ax2.plot(qf, np.maximum(0, 1 - binary_entropy(qf) - f_interp * binary_entropy(qf)), color="C0",
             label="with measured Cascade f")
    ax2.axvline(BB84_QBER_THRESHOLD, color="C3", ls="--", lw=1)
    ax2.set(xlabel="QBER", ylabel="secret bits / sifted bit", title="Cost of practical error correction")
    ax2.legend(frameon=False)
    fig.savefig(RESULTS / "cascade_performance.png", dpi=160)
    print(f"max residual-error frame rate: {max(residual):.2f} (caught by verification)")


def figure_privacy_amplification(rng):
    res = run_session(12_000, simulator_sampler(), rng, attack=InterceptResend(0.15))
    n = len(res.estimate.alice_key)
    known = intercept_resend_known_mask(res)
    parity = parity_matrix(res.cascade.parity_queries, n)
    seed = toeplitz_seed(n, n, rng)  # first l rows of this matrix = an l-bit Toeplitz hash
    lengths = np.unique(np.linspace(1, n, 40).astype(int))
    info = [eve_final_key_information(known, parity, seed, l) for l in lengths]
    secure_info = eve_final_key_information(known, parity, res.pa_seed, res.final_length)
    knee = n - known.sum() - res.cascade.leaked_bits
    print(f"PA: n={n} Eve-known={known.sum()} leak={res.cascade.leaked_bits} secure l={res.final_length} "
          f"Eve info at secure l={secure_info} QBER={res.estimate.qber:.4f}")

    fig, ax = plt.subplots(figsize=(6.8, 4.6), constrained_layout=True)
    ax.plot(lengths, info, "o-", ms=3, color="C1", label="Eve's exact information (GF(2) rank)")
    ax.plot([knee, n], [0, n - knee], color="0.5", ls=":", lw=1,
            label="naive count  l − (unknown − leaked)")
    ax.axvline(res.final_length, color="C2", lw=1.5, label=f"protocol key length l = {res.final_length:,}")
    ax.axvline(knee, color="0.5", ls="--", lw=0.8)
    ax.set(xlabel="final key length l (bits)", ylabel="Eve's information about final key (bits)",
           title=f"Privacy amplification, intercept-resend f = 0.15 (n = {n:,})")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(RESULTS / "privacy_amplification.png", dpi=160)


def figure_pipeline(rng):
    ps = np.linspace(0, 0.24, 13)
    n_raw = 40_000
    rows = []
    for p in ps:
        r = run_session(n_raw, simulator_sampler(p), rng)
        rows.append((len(r.sifted.alice) / n_raw, len(r.estimate.alice_key) / n_raw,
                     r.final_length / n_raw, r.estimate.qber, r.keys_match or r.final_length == 0))
        print(f"p={p:.3f}  Q={r.estimate.qber:.4f}  final/raw={rows[-1][2]:.4f}  {r.abort_reason or 'ok'}")
    rows = np.array(rows)
    assert rows[:, 4].all(), "final keys disagree"

    fig, ax = plt.subplots(figsize=(6.8, 4.6), constrained_layout=True)
    ax.plot(ps, rows[:, 0], "o-", ms=4, label="sifted")
    ax.plot(ps, rows[:, 1], "o-", ms=4, label="after parameter estimation")
    ax.plot(ps, rows[:, 2], "o-", ms=4, label="final secret key (Cascade + PA)")
    pf = np.linspace(0, 0.24, 300)
    ax.plot(pf, 0.5 * 0.9 * bb84_asymptotic_key_rate(pf / 2), color="0.5", ls=":", lw=1.2,
            label="asymptotic, ideal EC  0.45·(1 − 2h(p/2))")
    ax.set(xlabel="channel depolarizing probability p", ylabel="bits per raw round",
           title=f"End-to-end BB84 key yield (N = {n_raw:,} rounds)", ylim=(0, 0.55))
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(RESULTS / "pipeline_vs_noise.png", dpi=160)


def main():
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(21)
    figure_cascade(rng)
    figure_privacy_amplification(rng)
    figure_pipeline(rng)
    print(f"saved figures to {RESULTS}")


if __name__ == "__main__":
    main()
