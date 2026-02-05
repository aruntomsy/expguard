# Statistical utilities used by expguard diagnostics.
# - PSI provides a magnitude-based signal of distribution shift.
# - KS provides a hypothesis test for distributional equality.
#
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple, Optional
import numpy as np
from scipy import stats

def chi_square_srm(counts: Dict[str, int], expected: Optional[Dict[str, float]] = None) -> Tuple[float, float]:
    """Chi-square goodness-of-fit test for SRM.

    Parameters
    ----------
    counts: observed counts by arm
    expected: expected proportions by arm (defaults to uniform)

    Returns
    -------
    chi2_stat, p_value
    """
    arms = list(counts.keys())
    obs = np.array([counts[a] for a in arms], dtype=float)
    n = obs.sum()
    if expected is None:
        exp = np.full_like(obs, n / len(obs))
    else:
        exp = np.array([expected[a] * n for a in arms], dtype=float)
    chi2, p = stats.chisquare(obs, f_exp=exp)
    return float(chi2), float(p)

def ks_test(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Two-sample Kolmogorov–Smirnov (KS) test.

    The KS test is non-parametric and compares the empirical CDFs of two samples. In expguard it is used
    as a drift signal by comparing the distribution of a metric in an early vs late experiment segment.

    Returns
    -------
    ks_statistic, p_value
        Smaller p-values indicate the two samples are unlikely to come from the same distribution.
    """
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if len(x) == 0 or len(y) == 0:
        return float("nan"), float("nan")
    res = stats.ks_2samp(x, y)
    return float(res.statistic), float(res.pvalue)

def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI).

    PSI is a magnitude-based measure of distribution shift between a reference sample ("expected") and a
    comparison sample ("actual"). It is commonly used in production monitoring because it summarizes drift
    into a single interpretable number and is robust to noise.

    In expguard, PSI complements hypothesis tests (e.g., KS) by providing a drift *magnitude* signal.

    Returns
    -------
    psi : float
        Larger values indicate greater distribution shift.
    """
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    # Quantile bins on expected
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_perc = exp_counts / max(exp_counts.sum(), 1)
    act_perc = act_counts / max(act_counts.sum(), 1)
    eps = 1e-12
    exp_perc = np.clip(exp_perc, eps, None)
    act_perc = np.clip(act_perc, eps, None)
    return float(np.sum((act_perc - exp_perc) * np.log(act_perc / exp_perc)))

def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = ~np.isnan(a) & ~np.isnan(b)
    if mask.sum() < 3:
        return float("nan")
    return float(np.corrcoef(a[mask], b[mask])[0, 1])
