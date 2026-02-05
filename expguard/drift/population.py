from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd

from expguard.core.results import CheckResult

@dataclass(frozen=True)
class PopulationBalanceConfig:
    covariate_col: Optional[str] = None
    rel_mean_diff_warn: float = 0.05
    rel_mean_diff_fail: float = 0.10

def check_population_balance(
    df: pd.DataFrame,
    arm_col: str,
    baseline_arm: str,
    treatment_arm: str,
    cfg: PopulationBalanceConfig,
) -> CheckResult:
    if not cfg.covariate_col:
        return CheckResult(
            name="population_balance",
            status="pass",
            summary="No covariate_col provided; population balance check skipped.",
            details={"skipped": True},
        )
    col = cfg.covariate_col
    if col not in df.columns:
        return CheckResult(
            name="population_balance",
            status="pass",
            summary="covariate_col not in data; population balance check skipped.",
            details={"skipped": True, "covariate_col": col},
        )
    base = df[df[arm_col] == baseline_arm][col].astype(float).dropna()
    treat = df[df[arm_col] == treatment_arm][col].astype(float).dropna()
    if len(base) < 50 or len(treat) < 50:
        return CheckResult(
            name="population_balance",
            status="pass",
            summary="Insufficient data for population balance check; skipped.",
            details={"skipped": True, "n_base": len(base), "n_treat": len(treat)},
        )
    b = float(base.mean())
    t = float(treat.mean())
    rel = (t - b) / (abs(b) + 1e-12)
    status = "pass"
    if abs(rel) >= cfg.rel_mean_diff_fail:
        status = "fail"
    elif abs(rel) >= cfg.rel_mean_diff_warn:
        status = "warn"
    summary = f"Population mean diff={rel:.3f} (baseline={b:.3f}, treatment={t:.3f})." if status != "pass" else               "No substantial population imbalance detected."
    return CheckResult(
        name="population_balance",
        status=status,
        summary=summary,
        details={"covariate_col": col, "baseline_mean": b, "treatment_mean": t, "rel_mean_diff": rel,
                 "rel_mean_diff_warn": cfg.rel_mean_diff_warn, "rel_mean_diff_fail": cfg.rel_mean_diff_fail},
    )
