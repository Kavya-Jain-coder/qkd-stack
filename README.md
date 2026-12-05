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
| Attacks: intercept-resend, entangling probe, detectability, information trade-off | ✅ |
| Cascade error correction | ⏳ |
| Toeplitz privacy amplification | ⏳ |
| E91 with CHSH test, device-independent key rate | ⏳ |
| Finite-key analysis | ⏳ |
| IBM hardware campaign | ⏳ |

## Results so far

### BB84 under a noisy channel
![QBER and key rate vs channel noise](results/qber_vs_noise.png)

The measured QBER follows Q = p/2 for a depolarizing channel of strength p. Key
generation stops at the Shor–Preskill threshold, Q ≈ 11%.

### Eavesdropping: detectability
![Intercept-resend QBER and detection limit](results/attack_detectability.png)

**Left:** intercept-resend on a fraction f of the qubits, stacked on channel noise. Theory
gives Q = e + p/2 − e·p with e = f/4, and the simulation matches it at every noise level.
**Right:** the smallest f that Alice and Bob can detect against a calibrated noise
baseline, using an exact binomial test with 1% false-alarm rate and 99% power. Channel
noise hides Eve: at p = 0.1 with 10⁴ disclosed bits, she can intercept about 5% of the
qubits without being detected. This is why security proofs attribute **every** error to
Eve, instead of trying to tell noise and Eve apart.

### Eavesdropping: information trade-off
![Bob's vs Eve's information](results/information_tradeoff.png)

Eve's information about the sifted key, measured from her actual measurement records, is
plotted against the QBER she causes. Two attacks are shown:

- **Intercept-resend:** information f/2 at QBER f/4.
- **Entangling probe:** a controlled-RY(θ) gate, applied in a random basis, couples the
  signal to Eve's ancilla, which she later reads out with the optimal two-state
  (Helstrom) measurement. Its trade-off is Q = (1 − cos(θ/2))/4 and
  I_E = ½[1 − h((1 − sin(θ/2))/2)]. At weak coupling it nearly reaches the bound for the
  optimal individual attack (Fuchs et al., 1997).

Key extraction with one-way communication is possible while I_AB > I_AE. The break-even
QBER is 17.1% for intercept-resend, 15.3% for the probe and 14.6% for the optimal
individual attack. All three exceed 11%: the 11% threshold holds against *general*
(coherent) attacks, which are stronger than any individual attack.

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
python scripts/run_bb84.py --attack ir:0.3           # with intercept-resend on 30%
python scripts/attack_analysis.py                     # week-2 figures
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
src/qkd/attacks.py    attacks, their theory, Eve's information, detectability
src/qkd/security.py   entropy, key-rate bounds
src/qkd/backends.py   Aer (ideal/noisy) and IBM Runtime samplers
scripts/              experiments and figures
tests/                pytest suite
```
