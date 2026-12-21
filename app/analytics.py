"""Results-tab data shaping: mode filtering, RL-seed aggregation, ratio vs HEFT.

Pure pandas helpers (no Streamlit, no core imports). Each is defensive: missing
columns or a missing HEFT baseline degrade gracefully rather than raising.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from app.io_utils import find_column

# Canonical regime axes of the eval grid, in display order.
_MODE_AXES = ("noise_std", "beta", "failures")
_RL_PATTERN = re.compile(r"^rl@rl_seed(\d+)$")
RL_LABEL = "RL"

# Display names of the strategies as they appear in the eval CSVs.
_STRATEGY_NAMES = {
    "heft": "HEFT",
    "cpop": "CPOP",
    "min_min": "Min-Min",
    "wsg": "WSG",
    "random": "Random",
}


def strategy_name(name: object) -> str:
    """Human-readable name: ``min_min`` -> ``Min-Min``, ``rl@rl_seed0`` -> ``RL (seed 0)``."""
    text = str(name)
    match = _RL_PATTERN.match(text)
    if match:
        return f"{RL_LABEL} (seed {match.group(1)})"
    return _STRATEGY_NAMES.get(text, text)


def detect_mode_columns(df: pd.DataFrame) -> dict[str, str]:
    """Map each present regime axis to its actual column name (fuzzy, order-stable)."""
    found: dict[str, str] = {}
    for axis in _MODE_AXES:
        col = find_column(df.columns, [axis])
        if col is not None:
            found[axis] = col
    return found


def filter_by_mode(df: pd.DataFrame, selections: dict[str, object]) -> pd.DataFrame:
    """Keep rows matching every (column == value) selection; unknown columns ignored."""
    mask = pd.Series(True, index=df.index)
    for col, value in selections.items():
        if col in df.columns:
            mask &= df[col] == value
    return df[mask].copy()


def is_rl_strategy(name: object) -> bool:
    """True for per-seed RL strategy labels like ``rl@rl_seed0`` (not the aggregate)."""
    return bool(_RL_PATTERN.match(str(name)))


def aggregate_rl_seeds(
    df: pd.DataFrame, strategy_col: str = "strategy", rl_label: str = RL_LABEL
) -> pd.DataFrame:
    """Collapse ``rl@rl_seed*`` rows into one mean ``RL`` row; baselines untouched.

    Numeric columns are averaged across seeds; non-numeric (e.g. constant mode
    columns) take the first seed's value. Assumes the frame is already filtered to
    a single mode, matching how the UI calls it.
    """
    if strategy_col not in df.columns:
        return df.copy()
    is_rl = df[strategy_col].apply(is_rl_strategy)
    rl_rows = df[is_rl]
    rest = df[~is_rl].copy()
    if rl_rows.empty:
        return df.copy()
    aggregated: dict[str, object] = {}
    for col in df.columns:
        if col == strategy_col:
            aggregated[col] = rl_label
        elif pd.api.types.is_bool_dtype(df[col]):
            # bool regime columns (e.g. `failures`) are constant within a mode;
            # averaging would coerce them to float and break dtype/Arrow serialisation.
            aggregated[col] = rl_rows[col].iloc[0]
        elif pd.api.types.is_numeric_dtype(df[col]):
            aggregated[col] = rl_rows[col].mean()
        else:
            aggregated[col] = rl_rows[col].iloc[0]
    return pd.concat([rest, pd.DataFrame([aggregated])], ignore_index=True)


def relative_to_heft(
    df: pd.DataFrame,
    value_cols: Sequence[str],
    strategy_col: str = "strategy",
    heft_label: str = "heft",
) -> pd.DataFrame:
    """Divide each value column by the HEFT row's value (HEFT becomes 1.0).

    A ``<metric>_std`` column is scaled by the same baseline as its ``<metric>_mean``,
    so mean and spread stay in the same (relative) units.

    No HEFT row, or a zero baseline for a column, leaves that column untouched.
    """
    if strategy_col not in df.columns:
        return df.copy()
    lowered = df[strategy_col].astype(str).str.lower()
    heft_mask = lowered == heft_label.lower()
    if not heft_mask.any():
        heft_mask = lowered.str.contains(heft_label.lower(), regex=False)
    if not heft_mask.any():
        return df.copy()
    out = df.copy()
    heft_row = out[heft_mask].iloc[0]
    for col in value_cols:
        if col not in out.columns:
            continue
        baseline = heft_row[col]
        if pd.notna(baseline) and baseline != 0:
            out[col] = out[col] / baseline
            std_col = re.sub(r"_mean$", "_std", str(col))
            if std_col != col and std_col in out.columns:
                out[std_col] = out[std_col] / baseline
    return out


_PAIR_KEYS = ("noise_std", "beta", "failures", "dag_label", "noise_seed")


def paired_ratios(
    runs: pd.DataFrame,
    selections: Mapping[str, object] | None = None,
    family: str = "all",
    pool_rl: bool = True,
) -> pd.DataFrame:
    """Geometric mean of per-instance ratios to HEFT from raw runs (``eval_runs.csv``).

    Instances differ in size by orders of magnitude, so a ratio of arithmetic means is decided
    by the few largest graphs; pairing each run with HEFT on the same instance is not.

    ``family``: ``"synthetic"``, ``"bench"`` or ``"all"``. Only completed runs whose HEFT
    counterpart also completed are used. Empty frame when the data needed is missing.
    """
    metrics = ["makespan", "energy", "load_balance"]
    needed = {*_PAIR_KEYS, *metrics, "strategy"}
    if runs.empty or not needed <= set(runs.columns):
        return pd.DataFrame()
    df = filter_by_mode(runs, dict(selections)) if selections else runs
    if "completed" in df.columns:
        df = df[df["completed"].astype(bool)]
    synthetic = df["dag_label"].astype(str).str.startswith("synthetic")
    if family == "synthetic":
        df = df[synthetic]
    elif family == "bench":
        df = df[~synthetic]
    keys = list(_PAIR_KEYS)
    heft = df[df["strategy"] == "heft"].set_index(keys)[metrics]
    paired = df.join(heft, on=keys, rsuffix="_heft", how="inner")
    if paired.empty:
        return pd.DataFrame()
    logs = pd.DataFrame(
        {
            f"{m}_mean": np.log((paired[m] / paired[f"{m}_heft"]).where(lambda r: r > 0))
            for m in metrics
        }
    ).replace([np.inf, -np.inf], np.nan)
    names = paired["strategy"].astype(str)
    logs["strategy"] = names.where(~(pool_rl & names.map(is_rl_strategy)), "RL")
    grouped = logs.groupby("strategy")
    out = np.exp(grouped[[f"{m}_mean" for m in metrics]].mean())
    out["pairs"] = grouped.size()
    return out.reset_index()
