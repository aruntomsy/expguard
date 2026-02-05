"""
Marketplace interference and cannibalization example.

This example simulates a two-sided marketplace experiment where:
- Randomization is correct (SRM should pass)
- Instrumentation and time stability are healthy
- Outcomes are coupled at the group (geo) level, inducing interference
- The treatment reallocates outcomes across competing surfaces (cannibalization)

The goal is NOT to estimate treatment effect, but to demonstrate how expguard
surfaces violations of experimental assumptions even when an experiment
appears to run cleanly.
"""

import numpy as np
import pandas as pd
from expguard.utils.formatting import format_results

from expguard.core.experiment import Experiment
from expguard.orchestration.runner import run_diagnostics, DiagnosticsConfig
from expguard.interference.detectors import InterferenceConfig
from expguard.interference.cannibalization import CannibalizationConfig

def make_data(n=5000, seed=7):
    rng = np.random.default_rng(seed)
    # NOTE: 'unit_id' is treated as the randomization unit in this demo.
    unit_id = np.arange(n)
    arm = rng.choice(["control", "treatment"], size=n)
    ts = pd.to_datetime("2026-01-01") + pd.to_timedelta(rng.integers(0, 5, size=n), unit="D")
    geo = rng.choice(["US", "CA", "UK", "IN", "DE"], size=n, p=[0.4, 0.15, 0.15, 0.2, 0.1])
    surface = rng.choice(["A", "B"], size=n, p=[0.5, 0.5])

    # base revenue by geo
    geo_effect = {"US": 1.0, "CA": 0.9, "UK": 0.95, "IN": 0.7, "DE": 0.92}
    base = np.array([geo_effect[g] for g in geo])

    # Cannibalization: treatment shifts value from surface B to A with near-flat net effect
    noise = rng.normal(0, 0.2, size=n)
    rev = base + noise
    is_treat = (arm == "treatment")
    rev = rev + is_treat * (surface == "A") * 0.12
    rev = rev - is_treat * (surface == "B") * 0.10

    return pd.DataFrame({
        "unit_id": unit_id,
        "arm": arm,
        "ts": ts,
        "geo": geo,
        "surface": surface,
        "revenue": rev,
    })

if __name__ == "__main__":
    df = make_data()
    # Define the experiment interface for expguard.
    # This declares how columns map to experimental concepts
    # (randomization unit, arms, time, groups, surfaces, metrics).
    exp = Experiment(experiment_id="demo_cannibalization", unit_col="unit_id", arm_col="arm", ts_col="ts", surface_col="surface")

    cfg = DiagnosticsConfig(
        interference=InterferenceConfig(group_col="geo", min_group_size=100, corr_threshold_warn=0.10, corr_threshold_fail=0.25),
        cannibalization=CannibalizationConfig(surface_col="surface", share_shift_warn=0.03, share_shift_fail=0.07),
    )

    res = run_diagnostics(exp, df, metric_cols=["revenue"], config=cfg)
    # Render a compact, human-readable summary of diagnostic results.
    # The compact view highlights pass / warn / fail and key headline stats.
    print(format_results(res, mode="compact").to_string(index=False))
