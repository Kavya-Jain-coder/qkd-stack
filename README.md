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
| Cascade error correction with leakage accounting, hash verification | ✅ |
| Toeplitz privacy amplification, exact leakage analysis | ✅ |
| E91 with CHSH test, device-independent key rate, compromised-device attack | ✅ |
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

### Error correction: Cascade
![Cascade efficiency](results/cascade_performance.png)

The Cascade protocol (4 passes, first block size 0.73/Q) never left a residual error in
240 test frames of 10⁴ bits. It leaks f = 1.11–1.21 times the Shannon minimum n·h(Q),
which matches published figures for the original protocol. That overhead moves the
break-even QBER from 11% down to about 9.6% (right panel). After Cascade, the two keys
are compared with a 50-bit Toeplitz hash tag, which catches any remaining difference
with probability at least 1 − 10⁻¹⁵.

### Privacy amplification: proof that Eve ends with nothing
![Eve's exact information vs final key length](results/privacy_amplification.png)

Under intercept-resend, Eve knows some key bits exactly and has no information about the
rest, so her knowledge of the final key y = T·x can be computed **exactly** with GF(2)
linear algebra. Her information equals l − rank([T_U; P_U]) + rank(P_U), where U is the
set of bits she doesn't know, T is the Toeplitz hash matrix and P holds every Cascade
parity that was disclosed. Result: Eve has exactly 0 bits until the output length passes
(unknown bits − disclosed parities), and gains one bit per extra output bit after that.
The protocol's length, l = n[1 − h(Q_U)] − leak_EC − log₂(2/(ε_sec²·ε_cor)), sits well
below that point, because the bound must also hold against attacks far stronger than
intercept-resend.

### End-to-end key yield
![Key yield vs channel noise](results/pipeline_vs_noise.png)

The plot shows bits per raw round at each stage. Every session that produces a key ends
with byte-identical keys for Alice and Bob. The gap to the ideal curve comes from three
sources: Cascade's leakage above the Shannon limit, using the 99% worst-case QBER instead
of the point estimate, and the fixed 117-bit ε-overhead (ε_sec = 10⁻¹⁰, ε_cor = 10⁻¹⁵).
The finite-key module will tighten the parameter-estimation step.

### E91: device-independent QKD
![CHSH value and DI key rate under noise](results/e91_noise.png)

Alice and Bob share Bell pairs |Φ⁺⟩. Alice measures at angle 0 or π/2; Bob measures at
0, π/4 or −π/4. Rounds where both measured at angle 0 form the key, and the other
setting pairs give the CHSH value S. Every one of the six correlators matches
cos(θ_A − θ_B) exactly in statevector tests. Under depolarizing noise, S follows
2√2(1 − p)². The device-independent rate r = 1 − h(Q) − h((1 + √((S/2)² − 1))/2)
(Acín et al. 2007) has its threshold at Q = 7.1%, versus 11% for BB84. That gap is the
price of not trusting the devices.

### Why device independence matters
![Compromised devices](results/e91_device_attack.png)

Eve takes over a fraction f of the rounds with **pre-programmed devices**: both sides
output a shared random bit that she knows, whatever setting is chosen. The key-round
QBER stays at **exactly 0** for every f, so an analysis that trusts the devices would
accept the key at full rate. Only the Bell test exposes the attack: S falls along
(1 − f)·2√2 + 2f and reaches the classical bound at f = 1, where the protocol aborts. The
DI key rate (blue) always stays below the fraction Eve truly does not know (1 − f). An
exact GF(2) check (`test_compromised_rounds_leave_eve_nothing_after_pa`) confirms that
Eve has 0 bits of the final key.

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
python scripts/postprocessing_analysis.py             # week-3 figures
python scripts/run_e91.py --noise 0.02                # one DI-E91 session
python scripts/run_e91.py --compromised 1.0           # Eve's devices: Q = 0, S = 2, abort
python scripts/e91_analysis.py                        # week-4 figures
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
src/qkd/bb84.py            quantum layer, sifting, parameter estimation
src/qkd/attacks.py         attacks, their theory, Eve's information, detectability
src/qkd/e91.py             E91 / CHSH: Bell-pair circuits, correlators, compromised devices
src/qkd/reconciliation.py  Cascade error correction
src/qkd/amplification.py   Toeplitz hashing, verification, key length, exact leakage (GF(2))
src/qkd/pipeline.py        end-to-end BB84 and E91 sessions (shared Cascade + PA back end)
src/qkd/security.py        entropy, BB84 and device-independent key-rate bounds
src/qkd/backends.py        Aer (ideal/noisy) and IBM Runtime samplers
scripts/                   experiments and figures
tests/                     pytest suite
```
