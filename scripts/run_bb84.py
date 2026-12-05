"""Run one BB84 session and print a protocol report.

    python scripts/run_bb84.py --n 20000 --noise 0.06
    python scripts/run_bb84.py --n 4000 --ibm              # real QPU (least busy)
    python scripts/run_bb84.py --n 4000 --ibm ibm_torino   # specific QPU
    python scripts/run_bb84.py --attack ir:0.5             # intercept-resend on 50% of qubits
    python scripts/run_bb84.py --attack probe:1.2          # entangling probe, theta = 1.2 rad
"""

import argparse

import numpy as np

from qkd.attacks import EntanglingProbe, InterceptResend, eve_information
from qkd.backends import ibm_sampler, simulator_sampler
from qkd.bb84 import estimate_qber, generate_raw_rounds, sift
from qkd.security import BB84_QBER_THRESHOLD, bb84_asymptotic_key_rate


def parse_attack(spec: str | None):
    if spec is None:
        return None
    kind, _, value = spec.partition(":")
    if kind == "ir":
        return InterceptResend(float(value or 1.0))
    if kind == "probe":
        return EntanglingProbe(float(value or np.pi))
    raise SystemExit(f"unknown attack '{spec}' (use ir:<fraction> or probe:<theta>)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20_000, help="raw rounds")
    ap.add_argument("--noise", type=float, default=0.0, help="depolarizing p on the channel (sim)")
    ap.add_argument("--readout", type=float, default=0.0, help="readout flip prob (sim)")
    ap.add_argument("--sample-frac", type=float, default=0.1)
    ap.add_argument("--confidence", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=None, help="seeds protocol choices (not Aer shot noise)")
    ap.add_argument("--ibm", nargs="?", const="", default=None, metavar="BACKEND")
    ap.add_argument("--attack", default=None, metavar="SPEC", help="ir:<fraction> or probe:<theta>")
    args = ap.parse_args()
    attack = parse_attack(args.attack)

    rng = np.random.default_rng(args.seed)
    if args.ibm is not None:
        sampler, pm = ibm_sampler(args.ibm or None)
        source = f"IBM QPU {sampler.mode.name}"
    else:
        sampler, pm = simulator_sampler(args.noise, args.readout), None
        source = f"Aer (depolarizing p={args.noise}, readout={args.readout})"

    rounds = generate_raw_rounds(args.n, sampler, rng, pm, attack)
    sifted = sift(rounds)
    est = estimate_qber(sifted, args.sample_frac, rng, args.confidence)
    true_q = float(np.mean(est.alice_key != est.bob_key)) if len(est.alice_key) else float("nan")

    r_point = bb84_asymptotic_key_rate(est.qber)
    r_worst = bb84_asymptotic_key_rate(est.qber_upper)

    print(f"Backend            : {source}")
    print(f"Eavesdropper       : {attack!r}" if attack else "Eavesdropper       : none")
    print(f"Raw rounds         : {rounds.n}")
    print(f"Sifted key         : {len(sifted.alice)}  ({len(sifted.alice) / rounds.n:.3f})")
    print(f"Disclosed sample   : {est.n_sample}  ({est.n_errors} errors)")
    print(f"QBER estimate      : {est.qber:.4f}")
    print(f"QBER upper ({est.confidence:.0%})  : {est.qber_upper:.4f}")
    print(f"QBER on kept key   : {true_q:.4f}  (oracle, simulation diagnostic only)")
    print(f"Remaining key      : {len(est.alice_key)} bits")
    if attack:
        print(f"Eve's information  : {eve_information(rounds, sifted):.4f} bits/sifted bit (oracle)")
    print(f"Asymptotic rate    : {r_point:.4f} (point)  {r_worst:.4f} (worst-case Q)")
    verdict = "ABORT" if est.qber_upper >= BB84_QBER_THRESHOLD else "CONTINUE"
    print(f"Decision           : {verdict}  (threshold Q = {BB84_QBER_THRESHOLD:.2%})")


if __name__ == "__main__":
    main()
