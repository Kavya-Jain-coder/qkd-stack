# QKD-Stack

**End-to-End Quantum Key Distribution: BB84 and Device-Independent E91 with Finite-Key Security Analysis on IBM Quantum Hardware**

A full QKD pipeline, from qubits to a final secret key: quantum layer, attacks, error
correction, privacy amplification and security bounds. It runs on Aer and on real IBM QPUs
through the same `SamplerV2` interface.

> **Scope note.** On an IBM chip, Alice and Bob are qubits on the same processor, so the
> device noise plays the role of the channel. This is an emulation of QKD for studying
> protocols and security analysis. It is not a fiber or free-space link.

## Status

| Stage | Status |
|---|---|
| BB84 quantum layer, sifting, QBER estimation (Clopper–Pearson bound) | ✅ |
| Asymptotic key rate (Shor–Preskill, `1 − 2h(Q)`) | ✅ |
| Attacks: intercept-resend, entangling probe | ⏳ |
| Cascade error correction | ⏳ |
| Toeplitz privacy amplification | ⏳ |
| E91 with CHSH test, device-independent key rate | ⏳ |
| Finite-key analysis | ⏳ |
| IBM hardware campaign | ⏳ |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Usage

```bash
python scripts/run_bb84.py --n 20000 --noise 0.06     # noisy channel, simulated
python scripts/qber_vs_noise.py                       # results/qber_vs_noise.png
python scripts/run_bb84.py --n 4000 --ibm             # least-busy IBM QPU
```

For hardware, save credentials once:
`QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="...", instance="...")`.

## Design

- **8 circuits, not N.** Each round is one of 8 types (bit × Alice's basis × Bob's basis).
  Rounds are grouped by type and each type is submitted once, with shots set to the number
  of rounds of that type. Shots are independent, so this is statistically identical to one
  circuit per round, and a hardware session becomes a single job.
- **Explicit channel.** The channel is an `id` gate fenced by barriers, so the transpiler
  cannot cancel Alice's H against Bob's H. Noise models and attacks attach to it.
- **Aer seeding.** When Aer was given a fixed seed, the QBER varied about 1.3× more from run
  to run than binomial statistics predict. Unseeded runs match binomial. Simulations are
  therefore unseeded, and `--seed` only fixes the protocol's own random choices.

## Layout

```
src/qkd/bb84.py       quantum layer, sifting, parameter estimation
src/qkd/security.py   entropy, key-rate bounds
src/qkd/backends.py   Aer (ideal/noisy) and IBM Runtime samplers
scripts/              experiments and figures
tests/                pytest suite
```
