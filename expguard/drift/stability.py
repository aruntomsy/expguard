from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from expguard.core.results import CheckResult
from expguard.utils.stats import population_stability_index, ks_test  # PSI (magnitude) + KS (hypothesis test) drift signals

@dataclass(frozen=True)
class DriftConfig:
    psi_warn: float = 0.10
    psi_fail: float = 0.25
    ks_p_warn: float = 0.01
    min_rows_per_segment: int = 200

# Drift detection notes:
# - Drift is evaluated by comparing early vs late experiment segments (requires `ts_col`).
# - PSI quantifies the *magnitude* of distribution shift (robust monitoring signal).
# - KS is a non-parametric hypothesis test; low p-values indicate distributions differ.
# - Using both reduces false confidence from either signal alone.
#

def check_drift(
    df: pd.DataFrame,
    ts_col: Optional[str],
    metric_cols: List[str],
    cfg: DriftConfig,
) -> CheckResult:
    """Detect temporal drift by comparing early vs late experiment segments.

    Requires:
      - ts_col: a timestamp column to order rows.
      - metric_cols: numeric metrics to test for distributional shift.

    Signals:
      - PSI: magnitude-based distribution shift.
      - KS: non-parametric hypothesis test for distributional equality.
    """
    if not ts_col or ts_col not in df.columns:
        return CheckResult(
            name="drift",
            status="pass",
            summary="No ts_col provided; drift check skipped.",
            details={"skipped": True},
        )

    d = df.dropna(subset=[ts_col]).sort_values(ts_col)
    if len(d) < 2 * cfg.min_rows_per_segment:
        return CheckResult(
            name="drift",
            status="pass",
            summary="Insufficient rows for drift check; skipped.",
            details={"skipped": True, "n_rows": len(d)},
        )

    split = len(d) // 2
    early = d.iloc[:split]
    late = d.iloc[split:]
    details = {"split_midpoint": str(d.iloc[split][ts_col])}

    psi_by_metric: Dict[str, float] = {}
    ks_by_metric: Dict[str, Dict[str, float]] = {}
    max_psi = 0.0
    min_ks_p = 1.0

    # Compare early vs late segments for each metric.
    # - PSI quantifies the *magnitude* of distribution shift.
    # - KS tests whether early and late samples likely come from the same distribution (p-value).
    for m in metric_cols:
        e = early[m].to_numpy(dtype=float)
        l = late[m].to_numpy(dtype=float)
        psi = population_stability_index(e, l)
        ks_stat, ks_p = ks_test(e, l)

        psi_by_metric[m] = psi
        ks_by_metric[m] = {"ks": ks_stat, "p": ks_p}

        if not np.isnan(psi):
            max_psi = max(max_psi, psi)
        if not np.isnan(ks_p):
            min_ks_p = min(min_ks_p, ks_p)

    details["psi_by_metric"] = psi_by_metric
    details["ks_by_metric"] = ks_by_metric
    details["psi_warn"] = cfg.psi_warn
    details["psi_fail"] = cfg.psi_fail
    details["ks_p_warn"] = cfg.ks_p_warn

    status = "pass"
    reasons: List[str] = []

    if max_psi >= cfg.psi_fail:
        status = "fail"
        reasons.append(f"high PSI (max PSI={max_psi:.3f})")
    elif max_psi >= cfg.psi_warn:
        status = "warn"
        reasons.append(f"moderate PSI (max PSI={max_psi:.3f})")

    if min_ks_p <= cfg.ks_p_warn:
        if status == "pass":
            status = "warn"
        reasons.append(f"KS suggests distribution change (min p={min_ks_p:.2e})")

    summary = f"No substantial drift signals detected (max PSI={max_psi:.3f})."
    if reasons:
        summary = "Drift signals detected: " + "; ".join(reasons) + "."

    return CheckResult(name="drift", status=status, summary=summary, details=details)
