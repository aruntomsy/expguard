from dataclasses import dataclass
from typing import Tuple, Optional

@dataclass(frozen=True)
# Design notes:
# - Experiment defines the *data contract* between an experimentation system and expguard.
# - It intentionally avoids causal assumptions or estimation logic.
# - Required fields establish the minimal schema for diagnostics.
# - Optional fields enable specific checks (e.g., drift, interference, cannibalization).
# - Diagnostics whose required inputs are missing are skipped by design (fail-safe).
#
class Experiment:
    """Lightweight experiment descriptor and data contract.

    expguard expects a **long-form experiment table** where each row represents an observation for a
    single **randomization unit** under a single assigned experimental arm.

    Parameters
    ----------
    experiment_id:
        Unique identifier for the experiment.
    arms:
        Tuple of arm names. The first arm is treated as baseline (typically ``"control"``).
    unit_col:
        Column identifying the **randomization unit** — the entity at which treatment assignment occurs
        and independence is assumed (e.g., ``user_id``, ``request_id``, ``query_id``).
    arm_col:
        Column identifying the assigned experimental arm.
    ts_col:
        Optional event timestamp column. Enables drift and time-based regression checks.
    surface_col:
        Optional surface/channel column.

        A *surface* is a **mutually exclusive inventory slice or presentation context** within
        a marketplace or product experience. It represents *where the outcome was realized*.
        Examples include placement (`top_of_feed` vs `bottom_of_feed`), channel (`search` vs
        `recommendations`), inventory type (`sponsored` vs `organic`), or UI surface (`home`
        vs `detail`).

        When `surface_col` is provided, expguard can test for **cannibalization / redistribution**:
        treatment may increase outcomes on one surface while decreasing outcomes on another,
        producing apparent lift that is actually reallocation rather than net improvement.

        Guidance:
        - Use a dimension with a small number of meaningful buckets (typically 2–20).
        - Buckets should be mutually exclusive and collectively cover the traffic you analyze.
        - Avoid overly granular IDs (e.g., request_id) that explode cardinality.

    """

    experiment_id: str
    arms: Tuple[str, ...] = ("control", "treatment")
    unit_col: str = "unit_id"
    arm_col: str = "arm"
    ts_col: Optional[str] = None
    surface_col: Optional[str] = None

    @property
    def baseline_arm(self) -> str:
        return self.arms[0]
