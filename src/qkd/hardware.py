"""IBM hardware support: qubit selection from calibration data, shot chunking, job
recording, and noise-model prediction.

The same code runs against
* a real QPU (``QiskitRuntimeService``), or
* a fake backend (real calibration snapshot, local Aer with that device's noise model),
  used to rehearse a campaign before spending QPU time.
"""

from __future__ import annotations

import numpy as np
from qiskit.transpiler import generate_preset_pass_manager

MAX_SHOTS_DEFAULT = 100_000


def _err(target, op, qargs) -> float:
    try:
        props = target[op][qargs]
    except KeyError:
        return np.inf
    return props.error if props is not None and props.error is not None else np.inf


def two_qubit_gate(target) -> str:
    for g in ("cz", "ecr", "cx"):
        if g in target.operation_names:
            return g
    raise RuntimeError("backend has no supported two-qubit gate")


def best_qubit(backend) -> int:
    """Lowest readout + sx error. BB84's error rate is dominated by these."""
    t = backend.target
    scores = [_err(t, "measure", (q,)) + 2 * _err(t, "sx", (q,)) for q in range(backend.num_qubits)]
    return int(np.argmin(scores))


def best_pair(backend) -> tuple[int, int]:
    """Coupled pair with the lowest two-qubit gate + both readout errors (E91 Bell pair)."""
    t = backend.target
    g = two_qubit_gate(t)
    best, best_score = None, np.inf
    for qargs, props in t[g].items():
        if props is None or props.error is None:
            continue
        a, b = qargs
        score = props.error + _err(t, "measure", (a,)) + _err(t, "measure", (b,))
        if score < best_score:
            best, best_score = (a, b), score
    if best is None:
        raise RuntimeError("no calibrated two-qubit gate found")
    return best


def calibration_summary(backend, qubits) -> dict:
    t = backend.target
    out = {"backend": backend.name, "qubits": list(map(int, qubits)),
           "readout_error": {int(q): float(_err(t, "measure", (q,))) for q in qubits},
           "sx_error": {int(q): float(_err(t, "sx", (q,))) for q in qubits}}
    if len(qubits) == 2:
        g = two_qubit_gate(t)
        e = _err(t, g, tuple(qubits))
        if not np.isfinite(e):
            e = _err(t, g, tuple(reversed(qubits)))
        out[f"{g}_error"] = float(e)
    return out


def pass_manager(backend, layout):
    return generate_preset_pass_manager(optimization_level=1, backend=backend, initial_layout=list(layout))


class ChunkingSampler:
    """Wraps a SamplerV2 so the protocol code can request any shot count per circuit.

    IBM Runtime's SamplerV2 requires every PUB in a job to have the same shot count, and
    caps shots per PUB. Each circuit's request is therefore split into pieces of one common
    size c (<= max_shots); the last piece of each circuit is padded to c and the surplus
    shots are discarded. Shots are i.i.d., so truncation is unbiased. c is chosen to
    minimise executed shots plus a small per-PUB cost, so the overhead is typically a few
    percent. Every job id is recorded.
    """

    PUB_COST_SHOTS = 50  # discourages splitting into very many tiny PUBs

    def _piece_size(self, wanted: list[int]) -> int:
        cands = {min(self.max_shots, -(-w // m)) for w in wanted for m in range(1, 65)}

        def cost(c):
            pieces = sum(-(-w // c) for w in wanted)
            return c * pieces + self.PUB_COST_SHOTS * pieces

        return min(cands, key=cost)

    def __init__(self, sampler, max_shots: int = MAX_SHOTS_DEFAULT):
        self.sampler = sampler
        self.max_shots = max_shots
        self.job_ids: list[str] = []
        self.shots_requested = 0
        self.shots_executed = 0

    @property
    def mode(self):
        return getattr(self.sampler, "mode", None)

    def run(self, pubs):
        wanted = [int(p[2]) for p in pubs]
        c = self._piece_size(wanted)
        pieces, owner = [], []
        for i, (qc, params, shots) in enumerate(pubs):
            for _ in range(-(-shots // c)):
                pieces.append((qc, params, c))
                owner.append(i)
        job = self.sampler.run(pieces)
        jid = job.job_id() if callable(getattr(job, "job_id", None)) else str(getattr(job, "job_id", ""))
        self.job_ids.append(jid)
        self.shots_requested += sum(wanted)
        self.shots_executed += c * len(pieces)
        results = job.result()
        merged = [_MergedPub() for _ in pubs]
        for i, r in zip(owner, results):
            merged[i].add(r)
        for m, n in zip(merged, wanted):
            m.truncate(n)
        return _Done(merged)


class _Bits:
    def __init__(self):
        self.strings: list[str] = []

    def get_bitstrings(self):
        return self.strings


class _Data:
    def __init__(self):
        self._regs: dict[str, _Bits] = {}

    def __getattr__(self, name):
        try:
            return self.__dict__["_regs"][name]
        except KeyError as e:
            raise AttributeError(name) from e


class _MergedPub:
    def __init__(self):
        self.data = _Data()

    def add(self, pub_result):
        for name in pub_result.data.keys():
            self.data._regs.setdefault(name, _Bits()).strings.extend(getattr(pub_result.data, name).get_bitstrings())

    def truncate(self, n: int):
        for bits in self.data._regs.values():
            del bits.strings[n:]


class _Done:
    def __init__(self, merged):
        self._merged = merged

    def result(self):
        return self._merged


def open_backend(name: str, real: bool):
    """Return a backend object. real=False -> fake backend snapshot (local, free)."""
    if real:
        from qiskit_ibm_runtime import QiskitRuntimeService

        service = QiskitRuntimeService()
        return service.backend(name) if name else service.least_busy(operational=True, simulator=False)
    import qiskit_ibm_runtime.fake_provider as fp

    cls = "Fake" + name.removeprefix("ibm_").capitalize()
    if not hasattr(fp, cls):
        raise SystemExit(f"no fake backend {cls}")
    return getattr(fp, cls)()


def runtime_sampler(backend):
    from qiskit_ibm_runtime import SamplerV2

    return SamplerV2(mode=backend)


def noise_model_sampler(backend):
    """Local Aer sampler with the backend's current calibration noise model (prediction)."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import SamplerV2 as AerSampler

    sim = AerSimulator.from_backend(backend)
    return AerSampler(options={"backend_options": {"noise_model": sim.options.noise_model,
                                                   "coupling_map": sim.options.coupling_map,
                                                   "basis_gates": sim.options.basis_gates}})
