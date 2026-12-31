"""Core scoring and statistical test functions (Part G of spec, with G.4 sign fix).

All VaR and ES values are stored as positive numbers representing loss thresholds
(Loss L = -R, positive for losses).
"""
from __future__ import annotations

import math
import numpy as np
from scipy import stats


def pinball_loss(loss: np.ndarray, var: np.ndarray, level: float = 0.95) -> np.ndarray:
    """Quantile (pinball) loss in positive-loss coordinates (non-negative).

    For loss L = -R and positive VaR v at confidence level c in (0, 1):
        QL_c(L, v) = (1{L > v} - (1 - c)) * (L - v)
                   = c * (L - v)       if L > v
                   = (1 - c) * (v - L) if L <= v
    Note: Fixes the sign error in spec G.4's return-coordinate formula.
    """
    loss = np.asarray(loss, dtype=float)
    var = np.asarray(var, dtype=float)
    alpha = 1.0 - level
    hit = (loss > var).astype(float)
    return (hit - alpha) * (loss - var)


def fz0_loss(
    loss: np.ndarray,
    var: np.ndarray,
    es: np.ndarray,
    alpha: float = 0.025,
) -> np.ndarray:
    """Patton, Ziegel & Chen (2019) FZ0 joint VaR-ES loss in positive-loss coordinates.

    LFZ0 = (1 / (alpha * ES)) * 1{L >= VaR} * (L - VaR) + VaR / ES + log(ES) - 1
    Requires ES > 0. Lower is better.
    """
    loss = np.asarray(loss, dtype=float)
    var = np.asarray(var, dtype=float)
    es = np.asarray(es, dtype=float)
    if np.any(es <= 0):
        raise ValueError("FZ0 loss requires strictly positive ES.")
    hit = (loss >= var).astype(float)
    return (hit * (loss - var)) / (alpha * es) + (var / es) + np.log(es) - 1.0


def qlike_loss(rv: np.ndarray, sigma_hat: np.ndarray) -> np.ndarray:
    """QLIKE volatility loss: log(sigma^2) + RV / sigma^2. Requires sigma_hat > 0."""
    rv = np.asarray(rv, dtype=float)
    sigma_hat = np.asarray(sigma_hat, dtype=float)
    if np.any(sigma_hat <= 0):
        raise ValueError("QLIKE requires strictly positive sigma_hat.")
    v = sigma_hat ** 2
    return np.log(v) + rv / v


def brier_score(prob: np.ndarray, outcome: np.ndarray) -> float:
    prob = np.asarray(prob, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    return float(np.mean((prob - outcome) ** 2))


def newey_west_lrv(d: np.ndarray, lag: int) -> float:
    """Newey-West long-run variance with Bartlett kernel."""
    d = np.asarray(d, dtype=float)
    T = len(d)
    if T < 2:
        return float("nan")
    dm = d - np.mean(d)
    gamma0 = float(np.dot(dm, dm) / T)
    lrv = gamma0
    for k in range(1, min(lag, T - 1) + 1):
        w = 1.0 - k / (lag + 1.0)
        gk = float(np.dot(dm[k:], dm[:-k]) / T)
        lrv += 2.0 * w * gk
    return max(lrv, 1e-18)


def diebold_mariano(d: np.ndarray, lag: int, h_step: int = 1) -> tuple[float, float, float]:
    """Harvey-Leybourne-Newbold modified Diebold-Mariano test with Bartlett HAC.

    Returns (d_bar, dm_star, two_sided_p_value).
    """
    d = np.asarray(d, dtype=float)
    T = len(d)
    d_bar = float(np.mean(d))
    lrv = newey_west_lrv(d, lag)
    se = math.sqrt(lrv / T)
    if se <= 0:
        return d_bar, 0.0, 1.0
    dm = d_bar / se
    hln_factor = math.sqrt(max((T + 1.0 - 2.0 * h_step + h_step * (h_step - 1.0) / T) / T, 1e-12))
    dm_star = dm * hln_factor
    pval = float(2.0 * stats.t.sf(abs(dm_star), df=max(T - 1, 1)))
    return d_bar, dm_star, pval


def kupiec_uc_pvalue(hits: np.ndarray, p: float = 0.05) -> tuple[float, float]:
    """Kupiec unconditional coverage LR statistic and chi2(1) p-value."""
    hits = np.asarray(hits, dtype=int)
    T = len(hits)
    N = int(np.sum(hits))
    pi = N / T if T > 0 else 0.0

    def _xlogx(n: int, q: float) -> float:
        return 0.0 if n == 0 else n * math.log(max(q, 1e-300))

    ll_null = _xlogx(T - N, 1.0 - p) + _xlogx(N, p)
    ll_alt = _xlogx(T - N, 1.0 - pi) + _xlogx(N, pi)
    lr = max(0.0, -2.0 * (ll_null - ll_alt))
    pval = float(stats.chi2.sf(lr, df=1))
    return lr, pval
