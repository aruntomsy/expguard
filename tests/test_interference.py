import numpy as np
import pandas as pd
from expguard.interference.detectors import InterferenceConfig, check_interference

def test_interference_skips_without_group():
    df = pd.DataFrame({"arm": ["control", "treatment"], "revenue": [1.0, 1.1]})
    res = check_interference(df, arm_col="arm", baseline_arm="control", treatment_arm="treatment",
                             metric_cols=["revenue"], cfg=InterferenceConfig(group_col=None))
    assert res.details.get("skipped") is True

def test_interference_detects_corr():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(10), 300)
    arm = np.tile(np.repeat(["control", "treatment"], 150), 10)
    # group shocks affect both arms similarly -> correlation signal
    shock = np.repeat(rng.normal(0, 1, 10), 300)
    revenue = shock + rng.normal(0, 0.2, len(groups))
    df = pd.DataFrame({"geo": groups, "arm": arm, "revenue": revenue})
    cfg = InterferenceConfig(group_col="geo", min_group_size=100, corr_threshold_warn=0.05, corr_threshold_fail=0.10)
    res = check_interference(df, arm_col="arm", baseline_arm="control", treatment_arm="treatment",
                             metric_cols=["revenue"], cfg=cfg)
    assert res.status in ("warn", "fail")
