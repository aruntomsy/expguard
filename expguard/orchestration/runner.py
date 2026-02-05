from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from expguard.core.experiment import Experiment
from expguard.core.results import DiagnosticsResult, CheckResult

from expguard.integrity.srm import SRMConfig, check_srm
from expguard.integrity.regressions import RegressionConfig, check_instrumentation_regressions
from expguard.drift.stability import DriftConfig, check_drift
from expguard.drift.population import PopulationBalanceConfig, check_population_balance
from expguard.interference.detectors import InterferenceConfig, check_interference
from expguard.interference.cannibalization import CannibalizationConfig, check_cannibalization

@dataclass(frozen=True)
class DiagnosticsConfig:
    """Configuration for the standard diagnostic battery."""
    srm: SRMConfig = SRMConfig()
    regressions: RegressionConfig = RegressionConfig()
    drift: DriftConfig = DriftConfig()
    population: PopulationBalanceConfig = PopulationBalanceConfig()
    interference: InterferenceConfig = InterferenceConfig()
    cannibalization: CannibalizationConfig = CannibalizationConfig()

def run_diagnostics(
    experiment: Experiment,
    data: pd.DataFrame,
    metric_cols: List[str],
    config: Optional[DiagnosticsConfig] = None,
) -> DiagnosticsResult:
    """Run reliability diagnostics on an experiment dataset.

    Expected data interface
    -----------------------
    ``data`` must be in **long format**, where each row represents an observation
    associated with a single **randomization unit** and a single assigned arm.

    Required columns:
    - ``experiment.unit_col`` : randomization unit identifier (e.g., user_id, request_id)
    - ``experiment.arm_col``  : assigned experimental arm (e.g., control, treatment)
    - ``metric_cols``         : one or more numeric outcome metrics

    Optional columns (enable additional diagnostics):
    - ``experiment.ts_col`` : event timestamp (drift + time-bucket regression checks)
    - ``config.interference.group_col`` : grouping dimension for interference signals
      (e.g., geo, market, seller_id)
    - ``config.cannibalization.surface_col`` : surface/channel dimension for cannibalization
      (e.g., placement, inventory type)

    Behavior
    --------
    Diagnostics whose required columns are missing are **skipped by design** and will
    return a ``pass`` result with ``details={'skipped': True}``.
    """
    cfg = config or DiagnosticsConfig()

    # Validate basics
    missing = []
    for col in [experiment.unit_col, experiment.arm_col]:
        if col not in data.columns:
            missing.append(col)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    arm_col = experiment.arm_col
    arms = experiment.arms
    if len(arms) < 2:
        raise ValueError("Experiment must define at least two arms.")
    baseline_arm = arms[0]
    treatment_arm = arms[1]

    checks: List[CheckResult] = []

    # 1) SRM (randomization integrity)
    checks.append(check_srm(data, arm_col=arm_col, arms=arms, cfg=cfg.srm))

    # 2) Instrumentation regressions
    checks.append(
        check_instrumentation_regressions(
            data,
            arm_col=arm_col,
            baseline_arm=baseline_arm,
            treatment_arm=treatment_arm,
            metric_cols=metric_cols,
            ts_col=experiment.ts_col,
            cfg=cfg.regressions,
        )
    )

    # 3) Drift
    checks.append(check_drift(data, ts_col=experiment.ts_col, metric_cols=metric_cols, cfg=cfg.drift))

    # 4) Optional population balance
    checks.append(
        check_population_balance(
            data,
            arm_col=arm_col,
            baseline_arm=baseline_arm,
            treatment_arm=treatment_arm,
            cfg=cfg.population,
        )
    )

    # 5) Interference signals
    checks.append(
        check_interference(
            data,
            arm_col=arm_col,
            baseline_arm=baseline_arm,
            treatment_arm=treatment_arm,
            metric_cols=metric_cols,
            cfg=cfg.interference,
        )
    )

    # 6) Cannibalization (uses first metric by default)
    if metric_cols:
        cann_cfg = cfg.cannibalization
        # Use explicit surface_col from Experiment as a default if config not set
        if not cann_cfg.surface_col and experiment.surface_col:
            cann_cfg = CannibalizationConfig(surface_col=experiment.surface_col,
                                             share_shift_warn=cann_cfg.share_shift_warn,
                                             share_shift_fail=cann_cfg.share_shift_fail,
                                             min_surface_rows=cann_cfg.min_surface_rows)
        checks.append(
            check_cannibalization(
                data,
                arm_col=arm_col,
                baseline_arm=baseline_arm,
                treatment_arm=treatment_arm,
                metric=metric_cols[0],
                cfg=cann_cfg,
            )
        )
    else:
        checks.append(CheckResult(name="cannibalization", status="pass", summary="No metric_cols provided; skipped.", details={"skipped": True}))

    return DiagnosticsResult(experiment_id=experiment.experiment_id, checks=checks)
