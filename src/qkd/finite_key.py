"""Finite-key security bounds.

BB84 (general attacks)
----------------------
Tomamichel, Lim, Gisin, Renner, Nat. Commun. 3, 634 (2012). Key from n Z-basis sifted
bits; the phase-error rate is estimated from k X-basis sifted bits (all disclosed).
If the observed X-basis error rate is <= Q_tol, then

    l = n [1 - h(Q_tol + mu)] - leak_EC - log2(2 / (eps_sec^2 eps_cor)),
    mu = sqrt( (n + k)/(n k) * (k + 1)/k * ln(2 / eps_sec) )

is eps_sec-secret and eps_cor-correct against general (coherent) attacks.

Device-independent E91 (collective i.i.d. attacks only)
-------------------------------------------------------
* S is bounded below by Hoeffding on each of the 4 correlators (outcomes in [-1, 1]):
      S_low = S_hat - sum_ab sqrt(2 ln(4/eps_PE) / N_ab)
* Per-round entropy H(A|E) >= 1 - chi(S_low) (Acin et al. 2007), and the quantum AEP
  (Tomamichel, Colbeck, Renner, IEEE TIT 55, 5840 (2009)) turns it into a smooth
  min-entropy:
      H_min^eps_s(A^n|E^n) >= n [1 - chi(S_low)] - 4 sqrt(n) log2(2 + sqrt 2) sqrt(log2(2/eps_s^2))
  (eta = 2 + sqrt2 bounds the AEP constant for a binary A with classical-quantum E.)
* l = H_min - leak_EC - 2 log2(1/eps_PA) - log2(2/eps_cor).
Security against fully general attacks needs the entropy accumulation theorem
(Arnon-Friedman et al., Nat. Commun. 9, 459 (2018)); not implemented here.
"""

from __future__ import annotations

import numpy as np

from .security import binary_entropy, di_eve_holevo

# --------------------------------------------------------------------------- #
# BB84
# --------------------------------------------------------------------------- #
def bb84_mu(n: int, k: int, eps_sec: float) -> float:
    if n <= 0 or k <= 0:
        return np.inf
    return float(np.sqrt((n + k) / (n * k) * (k + 1) / k * np.log(2 / eps_sec)))


def bb84_finite_key_length(
    n: int, k: int, q_tol: float, leak_ec: float, eps_sec: float = 1e-10, eps_cor: float = 1e-15
) -> int:
    q = q_tol + bb84_mu(n, k, eps_sec)
    if q >= 0.5:
        return 0
    l = n * (1 - float(binary_entropy(q))) - leak_ec - np.log2(2 / (eps_sec**2 * eps_cor))
    return max(0, int(np.floor(l)))


def bb84_finite_rate(
    n_raw: float, qber: float, f_ec: float = 1.16, eps_sec: float = 1e-10, eps_cor: float = 1e-15,
    p_z_grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Best secret bits per raw round over the Z-basis probability p_z. Returns (rate, p_z).

    Both parties choose Z with probability p_z: n = N p_z^2 key bits, k = N (1-p_z)^2
    test bits. leak_EC = f_ec * n * h(Q).
    """
    if p_z_grid is None:
        p_z_grid = np.linspace(0.5, 0.995, 200)
    best = (0.0, float(p_z_grid[0]))
    for pz in p_z_grid:
        n, k = int(n_raw * pz**2), int(n_raw * (1 - pz) ** 2)
        if k < 1:
            continue
        l = bb84_finite_key_length(n, k, qber, f_ec * n * float(binary_entropy(qber)), eps_sec, eps_cor)
        if l / n_raw > best[0]:
            best = (l / n_raw, float(pz))
    return best


# --------------------------------------------------------------------------- #
# Device-independent (collective attacks)
# --------------------------------------------------------------------------- #
AEP_ETA = 2 + np.sqrt(2)


def hoeffding_chsh_lower(s_hat: float, counts: dict, eps_pe: float) -> float:
    """Lower bound on S, failure probability <= eps_pe (union bound over 4 correlators)."""
    dev = sum(np.sqrt(2 * np.log(4 / eps_pe) / n_ab) if n_ab > 0 else np.inf for n_ab in counts.values())
    return float(s_hat - dev)


def aep_penalty(n: int, eps_s: float) -> float:
    return float(4 * np.sqrt(n) * np.log2(AEP_ETA) * np.sqrt(np.log2(2 / eps_s**2)))


def split_eps(eps_sec: float) -> dict:
    """eps_sec = eps_PE + 2 eps_s + eps_PA, split evenly."""
    e = eps_sec / 4
    return {"pe": e, "s": e, "pa": e}


def di_finite_key_length(
    n: int, s_low: float, leak_ec: float, eps_sec: float = 1e-10, eps_cor: float = 1e-15
) -> int:
    if s_low <= 2:
        return 0
    eps = split_eps(eps_sec)
    h_min = n * (1 - float(di_eve_holevo(s_low))) - aep_penalty(n, eps["s"])
    l = h_min - leak_ec - 2 * np.log2(1 / eps["pa"]) - np.log2(2 / eps_cor)
    return max(0, int(np.floor(l)))


def di_finite_rate(
    n_raw: float, s_true: float, qber: float, f_ec: float = 1.16, eps_sec: float = 1e-10,
    eps_cor: float = 1e-15, p_key_grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Best secret bits per raw round over Bob's key-setting probability p.

    Alice: A0, A1 uniform. Bob: B0 with prob p, B1/B2 with (1-p)/2 each.
    Key rounds N p / 2; each CHSH correlator gets N (1-p)/4 rounds. Statistical
    fluctuations of S are covered by Hoeffding with S_hat = s_true.
    """
    if p_key_grid is None:
        p_key_grid = np.linspace(0.05, 0.99, 200)
    eps = split_eps(eps_sec)
    best = (0.0, float(p_key_grid[0]))
    for p in p_key_grid:
        n_key = int(n_raw * p / 2)
        n_ab = int(n_raw * (1 - p) / 4)
        if n_ab < 1 or n_key < 1:
            continue
        s_low = hoeffding_chsh_lower(s_true, {i: n_ab for i in range(4)}, eps["pe"])
        l = di_finite_key_length(n_key, s_low, f_ec * n_key * float(binary_entropy(qber)), eps_sec, eps_cor)
        if l / n_raw > best[0]:
            best = (l / n_raw, float(p))
    return best
