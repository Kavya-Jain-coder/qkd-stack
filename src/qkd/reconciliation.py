"""Cascade information reconciliation (Brassard & Salvail, EUROCRYPT 1993).

Bob corrects his key to match Alice's using public parity exchanges. Every parity
Alice discloses is leaked to Eve and is counted in ``leaked_bits``; the exact index
set of each disclosed parity is kept in ``parity_queries`` so leakage can be analysed
exactly (see amplification.eve_final_key_information).

Pass i uses block size k_i = k_1 * 2^i with k_1 = ceil(0.73 / Q). Pass 0 uses the
natural order, later passes a public random permutation. When a bit is corrected,
the block containing it in every earlier pass flips parity; any block that becomes
odd is searched again (the "cascade").
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .security import binary_entropy


@dataclass
class CascadeResult:
    corrected: np.ndarray
    leaked_bits: int
    block_sizes: list[int]
    parity_queries: list[np.ndarray] = field(repr=False)

    def efficiency(self, qber: float) -> float:
        """f = leak / (n h(Q)); 1 is the Shannon limit."""
        n = len(self.corrected)
        return self.leaked_bits / (n * float(binary_entropy(qber))) if qber > 0 else float("inf")


def initial_block_size(qber: float, n: int) -> int:
    return int(np.clip(np.ceil(0.73 / max(qber, 1e-9)), 4, n))


def cascade(
    alice: np.ndarray,
    bob: np.ndarray,
    qber_estimate: float,
    rng: np.random.Generator,
    n_passes: int = 4,
) -> CascadeResult:
    """Run Cascade. ``alice`` is only touched through disclosed parities."""
    n = len(alice)
    if len(bob) != n:
        raise ValueError("keys must have equal length")
    a = alice.astype(np.uint8)
    b = bob.astype(np.uint8).copy()
    queries: list[np.ndarray] = []

    def alice_parity(idx: np.ndarray) -> int:  # one public bit
        queries.append(idx)
        return int(a[idx].sum() & 1)

    def binary_search(idx: np.ndarray) -> int:
        # Block has odd error parity. Ask Alice for the first half's parity; recurse into
        # whichever half has odd error parity (the second half needs no disclosure).
        while len(idx) > 1:
            half = idx[: len(idx) // 2]
            if alice_parity(half) != (int(b[half].sum()) & 1):
                idx = half
            else:
                idx = idx[len(idx) // 2 :]
        return int(idx[0])

    perms, block_of, err_parity, sizes = [], [], [], []
    k1 = initial_block_size(qber_estimate, n)

    for i in range(n_passes):
        k = min(k1 * 2**i, n)
        perm = np.arange(n) if i == 0 else rng.permutation(n)
        starts = np.arange(0, n, k)
        blk = np.empty(n, dtype=np.int64)
        blk[perm] = np.arange(n) // k
        perms.append(perm)
        block_of.append(blk)
        sizes.append(k)

        a_par = np.add.reduceat(a[perm], starts) & 1
        b_par = np.add.reduceat(b[perm], starts) & 1
        queries.extend(perm[s : s + k] for s in starts)
        ep = (a_par ^ b_par).astype(bool)
        err_parity.append(ep)

        stack = [(i, int(j)) for j in np.flatnonzero(ep)]
        while stack:
            p, j = stack.pop()
            if not err_parity[p][j]:
                continue
            pos = binary_search(perms[p][j * sizes[p] : (j + 1) * sizes[p]])
            b[pos] ^= 1
            for q in range(len(perms)):
                jq = block_of[q][pos]
                err_parity[q][jq] = not err_parity[q][jq]
                if err_parity[q][jq]:
                    stack.append((q, int(jq)))

    return CascadeResult(b, len(queries), sizes, queries)
