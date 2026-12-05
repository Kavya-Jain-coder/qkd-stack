"""Sampler factories: ideal / noisy Aer simulation, and IBM hardware."""

from __future__ import annotations

from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from qiskit_aer.primitives import SamplerV2 as AerSampler


def channel_noise_model(depolarizing_p: float = 0.0, readout_p: float = 0.0) -> NoiseModel:
    """Depolarizing channel on the ``id`` (channel) gate plus symmetric readout error.

    Qiskit's depolarizing_error(p) replaces the state with I/2 with probability p, so
    the expected QBER is p/2 (+ readout contribution).
    """
    nm = NoiseModel()
    if depolarizing_p > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(depolarizing_p, 1), ["id"])
    if readout_p > 0:
        nm.add_all_qubit_readout_error(
            ReadoutError([[1 - readout_p, readout_p], [readout_p, 1 - readout_p]])
        )
    return nm


def simulator_sampler(depolarizing_p: float = 0.0, readout_p: float = 0.0, seed: int | None = None):
    """Aer SamplerV2 with an optional channel noise model.

    Leave ``seed=None`` for statistics. Measured: with a fixed Aer seed, the QBER
    spread across runs of the 8-PUB BB84 job is ~1.3x the binomial value (mean is
    unbiased), i.e. shot noise is correlated. Unseeded runs match binomial. Use a
    seed only for exact-replay debugging.
    """
    backend_options = {}
    if depolarizing_p > 0 or readout_p > 0:
        backend_options["noise_model"] = channel_noise_model(depolarizing_p, readout_p)
    return AerSampler(seed=seed, options={"backend_options": backend_options})


def ibm_sampler(backend_name: str | None = None):
    """Return (sampler, pass_manager) for a real IBM QPU.

    Needs saved credentials: QiskitRuntimeService.save_account(token=..., ...).
    With no backend_name the least-busy operational device is used.
    """
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    service = QiskitRuntimeService()
    backend = (
        service.backend(backend_name)
        if backend_name
        else service.least_busy(operational=True, simulator=False)
    )
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    return SamplerV2(mode=backend), pm
