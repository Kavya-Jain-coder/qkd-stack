"""Run one full BB84 session (quantum layer -> final secret key) and print a report.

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
from qkd.pipeline import run_session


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

    res = run_session(args.n, sampler, rng, pm, attack,
                      sample_fraction=args.sample_frac, confidence=args.confidence)
    rounds, sifted, est, casc = res.rounds, res.sifted, res.estimate, res.cascade
    true_q = float(np.mean(est.alice_key != est.bob_key)) if len(est.alice_key) else float("nan")

    print(f"Backend            : {source}")
    print(f"Eavesdropper       : {attack!r}" if attack else "Eavesdropper       : none")
    print(f"Raw rounds         : {rounds.n}")
    print(f"Sifted key         : {len(sifted.alice)}  ({len(sifted.alice) / rounds.n:.3f})")
    print(f"Disclosed sample   : {est.n_sample}  ({est.n_errors} errors)")
    print(f"QBER estimate      : {est.qber:.4f}")
    print(f"{f'QBER upper ({est.confidence:.0%})':<19}: {est.qber_upper:.4f}")
    print(f"QBER on kept key   : {true_q:.4f}  (oracle, simulation diagnostic only)")
    print(f"Key before EC      : {len(est.alice_key)} bits")
    if attack:
        print(f"Eve's information  : {eve_information(rounds, sifted):.4f} bits/sifted bit (oracle, before PA)")
    if casc is not None:
        print(f"Cascade leakage    : {casc.leaked_bits} bits  (efficiency f = {casc.efficiency(max(true_q, 1e-9)):.3f})")
        print(f"Verification       : {'passed' if res.verified else 'FAILED'}")
    if res.abort_reason:
        print(f"Result             : ABORT ({res.abort_reason})")
    else:
        print(f"Final secret key   : {res.final_length} bits  ({res.secret_bits_per_round:.4f} per raw round)")
        print(f"Alice == Bob       : {res.keys_match}")
        print(f"Key (first 64)     : {''.join(map(str, res.alice_final[:64]))}")

if __name__ == "__main__":
    main()
