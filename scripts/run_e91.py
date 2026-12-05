"""Run one device-independent E91 session (Bell pairs -> CHSH test -> final key).

    python scripts/run_e91.py --n 100000 --noise 0.02
    python scripts/run_e91.py --compromised 0.3        # Eve pre-programs 30% of rounds
    python scripts/run_e91.py --n 20000 --ibm          # real QPU (least busy)
"""

import argparse

import numpy as np

from qkd.backends import ibm_sampler, simulator_sampler
from qkd.e91 import CompromisedDevices
from qkd.pipeline import run_e91_session
from qkd.security import bb84_asymptotic_key_rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000, help="raw rounds")
    ap.add_argument("--noise", type=float, default=0.0, help="depolarizing p on each qubit (sim)")
    ap.add_argument("--readout", type=float, default=0.0)
    ap.add_argument("--compromised", type=float, default=None, metavar="F")
    ap.add_argument("--sample-frac", type=float, default=0.1)
    ap.add_argument("--confidence", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=None, help="seeds protocol choices (not Aer shot noise)")
    ap.add_argument("--ibm", nargs="?", const="", default=None, metavar="BACKEND")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    if args.ibm is not None:
        sampler, pm = ibm_sampler(args.ibm or None)
        source = f"IBM QPU {sampler.mode.name}"
    else:
        sampler, pm = simulator_sampler(args.noise, args.readout), None
        source = f"Aer (depolarizing p={args.noise} per qubit, readout={args.readout})"
    attack = CompromisedDevices(args.compromised) if args.compromised is not None else None

    res = run_e91_session(args.n, sampler, rng, pm, attack,
                          sample_fraction=args.sample_frac, confidence=args.confidence)
    c, est, casc = res.chsh, res.estimate, res.cascade

    print(f"Backend            : {source}")
    print(f"Eve                : {attack!r}" if attack else "Eve                : none")
    print(f"Raw rounds         : {res.rounds.n}")
    print("CHSH correlators   : " + "  ".join(f"E(A{a},B{b})={e:+.4f}" for (a, b), e in c.correlators.items()))
    print(f"CHSH value S       : {c.s:.4f} ± {c.sigma:.4f}  ({c.violation_sigmas:.1f} σ above classical bound 2)")
    print(f"{f'S lower ({est.confidence:.0%})':<19}: {c.lower_bound(est.confidence):.4f}")
    print(f"Key rounds         : {len(res.sifted.alice)}")
    print(f"QBER estimate      : {est.qber:.4f}  (upper {est.qber_upper:.4f})")
    print(f"Trusted-device view: BB84 rate {bb84_asymptotic_key_rate(est.qber):.4f} (would ignore S)")
    print(f"Eve bound χ(S_low) : {res.eve_bound:.4f} bits per key bit")
    if casc is not None:
        print(f"Cascade leakage    : {casc.leaked_bits} bits")
    if res.abort_reason:
        print(f"Result             : ABORT ({res.abort_reason})")
    else:
        print(f"Final secret key   : {res.final_length} bits  ({res.final_length / len(est.alice_key):.3f} per key bit)")
        print(f"Alice == Bob       : {res.keys_match}")
        print(f"Key (first 64)     : {''.join(map(str, res.alice_final[:64]))}")


if __name__ == "__main__":
    main()
