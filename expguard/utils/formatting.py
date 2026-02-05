from __future__ import annotations

from typing import Any, Dict
import math

import pandas as pd


def _safe_max_from_dict(d: Any) -> float:
    """Return max of dict values if dict-like and numeric; else NaN."""
    if not isinstance(d, dict) or len(d) == 0:
        return float("nan")
    vals = []
    for v in d.values():
        try:
            vals.append(float(v))
        except Exception:
            continue
    return max(vals) if vals else float("nan")


def _safe_min_p_from_ks_dict(d: Any) -> float:
    """Extract min p-value from a dict like {'metric': {'ks': ..., 'p': ...}}."""
    if not isinstance(d, dict) or len(d) == 0:
        return float("nan")
    ps = []
    for _, sub in d.items():
        if isinstance(sub, dict) and "p" in sub:
            try:
                ps.append(float(sub["p"]))
            except Exception:
                continue
    return min(ps) if ps else float("nan")


def _fmt(x: Any, ndigits: int = 4) -> str:
    """Human-friendly formatting: numbers get compact sci/decimal, NaNs -> ''."""
    if x is None:
        return ""
    try:
        xf = float(x)
        if math.isnan(xf):
            return ""
        if abs(xf) < 1e-3 and xf != 0:
            return f"{xf:.2e}"
        return f"{xf:.{ndigits}g}"
    except Exception:
        return str(x)


def format_results(
    results: pd.DataFrame,
    mode: str = "compact",
    include_check_name: bool = True,
) -> pd.DataFrame | Dict[str, Any]:
    """Format expguard results for humans or downstream systems.

    Parameters
    ----------
    results:
        Wide results DataFrame (index=check name) with columns like:
        - status, summary
        - detail_* columns (check-specific evidence)
    mode:
        - "compact": recommended human-friendly view (README/examples)
        - "full": unchanged wide table
        - "json": structured dict for logging / programmatic use
    include_check_name:
        If True, include the check name as a column (compact mode).

    Returns
    -------
    pd.DataFrame (compact/full) or Dict[str, Any] (json)
    """
    if mode not in {"compact", "full", "json"}:
        raise ValueError("mode must be one of: 'compact', 'full', 'json'")

    if mode == "full":
        return results

    # Accept either a pandas DataFrame or a DiagnosticsResult-like object.
    if hasattr(results, "to_frame") and not isinstance(results, pd.DataFrame):
        results = results.to_frame()
    elif hasattr(results, "to_dataframe") and not isinstance(results, pd.DataFrame):
        results = results.to_dataframe()
    df = results.copy()
    # If the results already include a 'check' column, prefer it over the index.
    if "check" in df.columns:
        df = df.set_index("check")
    if df.index.name is None or df.index.name == "":
        df.index.name = "check"

    if mode == "json":
        out: Dict[str, Any] = {}
        for check, row in df.iterrows():
            out[str(check)] = {k: row[k] for k in df.columns}
        return out

    rows = []
    for check, row in df.iterrows():
        check = str(check)
        status = row.get("status", "")
        summary = row.get("summary", "")

        headline: Dict[str, Any] = {}

        if check == "srm":
            headline["p_value"] = row.get("detail_p_value", row.get("detail_p", float("nan")))

        elif check == "drift":
            psi_by_metric = row.get("detail_psi_by_metric")
            ks_by_metric = row.get("detail_ks_by_metric")
            headline["max_psi"] = _safe_max_from_dict(psi_by_metric)
            headline["min_ks_p"] = _safe_min_p_from_ks_dict(ks_by_metric)

        elif check == "interference":
            headline["max_corr"] = row.get("detail_max_corr", float("nan"))
            headline["group_col"] = row.get("detail_group_col", "")

        elif check == "cannibalization":
            headline["net_lift"] = row.get("detail_net_lift", float("nan"))
            headline["max_share_shift"] = row.get("detail_max_share_shift", float("nan"))
            headline["top_surface"] = row.get("detail_top_shift_surface", "")

        compact_row: Dict[str, Any] = {"status": status, "summary": summary}
        if include_check_name:
            compact_row = {"check": check, **compact_row}

        for k, v in headline.items():
            if k in {"group_col", "top_surface"}:
                compact_row[k] = "" if v is None else str(v)
            else:
                compact_row[k] = _fmt(v)

        rows.append(compact_row)

    out_df = pd.DataFrame(rows)

    severity = {"fail": 0, "warn": 1, "pass": 2, "skip": 3}
    out_df["_sev"] = out_df["status"].map(lambda s: severity.get(str(s), 99))
    sort_key = "check" if include_check_name and "check" in out_df.columns else "status"
    out_df = out_df.sort_values(["_sev", sort_key]).drop(columns=["_sev"])

    return out_df
