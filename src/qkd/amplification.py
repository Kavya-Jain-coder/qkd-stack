"""Error verification, privacy amplification and exact leakage accounting.

Toeplitz hashing is a 2-universal family, so by the leftover hash lemma an output of
length

    l = n [1 - h(e_ph)] - leak_EC - log2(2 / (eps_sec^2 eps_cor))

is eps_sec-secret against any Eve (Tomamichel et al., Nat. Commun. 3, 634 (2012)),
where e_ph is an upper bound on the phase-error rate. Here e_ph is bounded by the
bit-error upper confidence bound from the disclosed sample; the finite-size correction
for using one sample to bound a different set of bits is added in the finite-key module.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import toeplitz
from scipy.signal import fftconvolve

from .security import binary_entropy


# --------------------------------------------------------------------------- #
# Toeplitz hashing
# --------------------------------------------------------------------------- #
def toeplitz_seed(n_in: int, n_out: int, rng: np.random.Generator) -> np.ndarray:
    """Public random seed: n_in + n_out - 1 bits define an n_out x n_in Toeplitz matrix."""
    return rng.integers(0, 2, n_in + n_out - 1, dtype=np.uint8)


def toeplitz_matrix(seed: np.ndarray, n_in: int, n_out: int) -> np.ndarray:
    """T[i, j] = seed[i - j + n_in - 1]. Explicit matrix, for analysis/tests only."""
    col = seed[n_in - 1 : n_in - 1 + n_out]
    row = seed[n_in - 1 :: -1]
    return toeplitz(col, row).astype(np.uint8)


def toeplitz_hash(x: np.ndarray, n_out: int, seed: np.ndarray) -> np.ndarray:
    """y = T x mod 2 in O(n log n) via FFT convolution: y_i = (seed * x)[i + n - 1]."""
    n = len(x)
    if len(seed) != n + n_out - 1:
        raise ValueError("seed length must be n_in + n_out - 1")
    if n_out == 0:
        return np.zeros(0, dtype=np.uint8)
    conv = fftconvolve(seed.astype(np.float64), x.astype(np.float64))
    return (np.rint(conv[n - 1 : n - 1 + n_out]).astype(np.int64) & 1).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Verification and key length
# --------------------------------------------------------------------------- #
def verification_tag_length(eps_cor: float) -> int:
    return int(np.ceil(np.log2(1 / eps_cor)))


def verify(alice: np.ndarray, bob: np.ndarray, eps_cor: float, rng: np.random.Generator) -> bool:
    """Compare Toeplitz hashes; keys that differ pass with probability <= 2^-t = eps_cor."""
    t = verification_tag_length(eps_cor)
    seed = toeplitz_seed(len(alice), t, rng)
    return bool(np.array_equal(toeplitz_hash(alice, t, seed), toeplitz_hash(bob, t, seed)))


def key_length(
    n: int, eve_bits_per_bit: float, leak_ec: int, eps_sec: float = 1e-10, eps_cor: float = 1e-15
) -> int:
    """l = n (1 - eve_bits_per_bit) - leak_EC - log2(2 / (eps_sec^2 eps_cor)), floored at 0.

    ``eve_bits_per_bit`` is the protocol-specific bound on Eve's knowledge per key bit:
    h(e_ph) for BB84, chi(S) for device-independent QKD."""
    l = n * (1 - eve_bits_per_bit) - leak_ec - np.log2(2 / (eps_sec**2 * eps_cor))
    return max(0, int(np.floor(l)))


def secure_key_length(
    n: int, phase_error_upper: float, leak_ec: int, eps_sec: float = 1e-10, eps_cor: float = 1e-15
) -> int:
    """BB84: Eve's knowledge per bit is bounded by h(phase-error upper bound)."""
    return key_length(n, float(binary_entropy(phase_error_upper)), leak_ec, eps_sec, eps_cor)


# --------------------------------------------------------------------------- #
# Exact leakage analysis (erasure-type Eve, e.g. intercept-resend)
# --------------------------------------------------------------------------- #
def gf2_rank(m: np.ndarray) -> int:
    """Rank over GF(2) of a 0/1 matrix, bit-packed into uint64 words."""
    m = np.asarray(m, dtype=np.uint8)
    rows, cols = m.shape
    if rows == 0 or cols == 0:
        return 0
    pad = (-cols) % 64
    packed = np.packbits(np.pad(m, ((0, 0), (0, pad))), axis=1, bitorder="little")
    w = np.ascontiguousarray(packed).view(np.uint64)
    rank = 0
    for c in range(cols):
        word, bit = divmod(c, 64)
        bitv = np.uint64(bit)
        hits = np.flatnonzero((w[rank:, word] >> bitv) & np.uint64(1))
        if hits.size == 0:
            continue
        p = rank + hits[0]
        if p != rank:
            w[[rank, p]] = w[[p, rank]]
        below = rank + 1 + np.flatnonzero((w[rank + 1 :, word] >> bitv) & np.uint64(1))
        if below.size:
            w[below] ^= w[rank]
        rank += 1
        if rank == rows:
            break
    return rank


def parity_matrix(queries: list[np.ndarray], n: int) -> np.ndarray:
    p = np.zeros((len(queries), n), dtype=np.uint8)
    for r, idx in enumerate(queries):
        p[r, idx] = 1
    return p


def eve_final_key_information(
    known: np.ndarray, parity: np.ndarray, seed: np.ndarray, n_out: int
) -> int:
    """Exact bits Eve holds about the final key, for an Eve who knows a subset of key bits
    perfectly (``known`` mask) and nothing about the rest, plus all disclosed parities.

    With x_U uniform and Eve holding P_U x_U, the final key y = T x has
        I(y; Eve) = l - rank([T_U; P_U]) + rank(P_U).
    """
    n = len(known)
    t_u = toeplitz_matrix(seed, n, n_out)[:, ~known]
    p_u = parity[:, ~known]
    return int(n_out - gf2_rank(np.vstack([t_u, p_u])) + gf2_rank(p_u))
