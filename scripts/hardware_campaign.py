"""Collect QKD data on an IBM backend. Saves raw rounds + provenance; analysis is separate.

    python scripts/hardware_campaign.py --backend fez               # rehearsal on fake Fez (local, free)
    python scripts/hardware_campaign.py --backend ibm_fez --real    # real QPU (uses QPU time)
    python scripts/hardware_campaign.py --real                      # least-busy real QPU

Experiments (default sizes, ~340k shots total):
    bb84      100k rounds, p_z = 0.8 (finite-key BB84)
    bb84_ir    40k rounds, intercept-resend on 50% of qubits (mid-circuit measurement)
    e91       200k rounds, uniform settings (CHSH test)
Output: results/hardware/<backend>_<UTC timestamp>/{*.npz, campaign.json}
"""

import argparse
import dataclasses
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from qkd.attacks import InterceptResend
from qkd.bb84 import generate_raw_rounds
from qkd.e91 import generate_e91_rounds
from qkd.hardware import (
    ChunkingSampler,
    best_pair,
    best_qubit,
    calibration_summary,
    open_backend,
    pass_manager,
    runtime_sampler,
)

ROOT = Path(__file__).resolve().parents[1] / "results" / "hardware"


def save_rounds(path: Path, rounds) -> None:
    arrays = {k: v for k, v in dataclasses.asdict(rounds).items() if v is not None}
    np.savez_compressed(path, **arrays)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="", help="e.g. ibm_fez (real) or fez (fake)")
    ap.add_argument("--real", action="store_true", help="run on the real QPU")
    ap.add_argument("--n-bb84", type=int, default=100_000)
    ap.add_argument("--n-ir", type=int, default=40_000)
    ap.add_argument("--n-e91", type=int, default=200_000)
    ap.add_argument("--only", nargs="*", choices=["bb84", "bb84_ir", "e91"], default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    if not args.real and not args.backend:
        raise SystemExit("rehearsal needs --backend (e.g. fez)")

    backend = open_backend(args.backend, args.real)
    max_shots = getattr(getattr(backend, "configuration", lambda: None)(), "max_shots", None) or 100_000
    q, pair = best_qubit(backend), best_pair(backend)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / f"{backend.name}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    todo = args.only or ["bb84", "bb84_ir", "e91"]

    record = {"backend": backend.name, "real_hardware": args.real, "utc": stamp,
              "seed": args.seed, "experiments": {}}
    print(f"backend {backend.name} ({'REAL QPU' if args.real else 'fake snapshot, local'})  "
          f"qubit {q}  pair {pair}  -> {out}")

    plan = {
        "bb84": dict(n=args.n_bb84, layout=[q], kw=dict(p_z=0.8)),
        "bb84_ir": dict(n=args.n_ir, layout=[q], kw=dict(attack=InterceptResend(0.5))),
        "e91": dict(n=args.n_e91, layout=list(pair), kw={}),
    }
    for name in todo:
        spec = plan[name]
        sampler = ChunkingSampler(runtime_sampler(backend), max_shots)
        pm = pass_manager(backend, spec["layout"])
        t0 = time.time()
        if name == "e91":
            rounds = generate_e91_rounds(spec["n"], sampler, rng, pm)
        else:
            rounds = generate_raw_rounds(spec["n"], sampler, rng, pm, **spec["kw"])
        save_rounds(out / f"{name}.npz", rounds)
        params = {k: (repr(v) if k == "attack" else v) for k, v in spec["kw"].items()}
        record["experiments"][name] = {
            "rounds": spec["n"], "layout": spec["layout"], "params": params,
            "calibration": calibration_summary(backend, spec["layout"]),
            "job_ids": sampler.job_ids, "shots_executed": sampler.shots_executed,
            "wall_seconds": round(time.time() - t0, 1),
        }
        print(f"  {name:8s} {spec['n']:>7,} rounds  jobs {sampler.job_ids}  {time.time() - t0:.1f}s")
        (out / "campaign.json").write_text(json.dumps(record, indent=2))  # save as we go

    print(f"saved {out}")


if __name__ == "__main__":
    main()
