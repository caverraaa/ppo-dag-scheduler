"""Tests for app/analytics.py — Results-tab data shaping (no Streamlit)."""

import pandas as pd
import pytest

from app.analytics import (
    aggregate_rl_seeds,
    detect_mode_columns,
    filter_by_mode,
    is_rl_strategy,
    paired_ratios,
    relative_to_heft,
    strategy_name,
)

# --- mode detection / filtering -------------------------------------------


def test_detect_mode_columns_finds_all_three():
    df = pd.DataFrame(columns=["noise_std", "beta", "failures", "strategy", "makespan_mean"])
    assert detect_mode_columns(df) == {
        "noise_std": "noise_std",
        "beta": "beta",
        "failures": "failures",
    }


def test_detect_mode_columns_partial():
    df = pd.DataFrame(columns=["beta", "strategy"])
    assert detect_mode_columns(df) == {"beta": "beta"}


def test_filter_by_mode_selects_single_mode():
    df = pd.DataFrame(
        {
            "noise_std": [0.0, 0.1],
            "beta": [2.0, 2.0],
            "strategy": ["heft", "heft"],
            "makespan_mean": [10.0, 20.0],
        }
    )
    out = filter_by_mode(df, {"noise_std": 0.0, "beta": 2.0})
    assert len(out) == 1
    assert out.iloc[0]["makespan_mean"] == 10.0


def test_filter_by_mode_ignores_unknown_columns():
    df = pd.DataFrame({"beta": [2.0, 5.0], "strategy": ["heft", "heft"]})
    out = filter_by_mode(df, {"beta": 5.0, "missing": 1})
    assert len(out) == 1
    assert out.iloc[0]["beta"] == 5.0


# --- RL strategy detection / seed aggregation -----------------------------


def test_is_rl_strategy():
    assert is_rl_strategy("rl@rl_seed0")
    assert is_rl_strategy("rl@rl_seed12")
    assert not is_rl_strategy("heft")
    assert not is_rl_strategy("RL")


def test_aggregate_rl_seeds_means_rl_rows_into_one():
    df = pd.DataFrame(
        {
            "strategy": ["rl@rl_seed0", "rl@rl_seed1", "heft"],
            "makespan_mean": [10.0, 20.0, 8.0],
            "energy_mean": [1.0, 3.0, 2.0],
        }
    )
    out = aggregate_rl_seeds(df)
    rl = out[out["strategy"] == "RL"]
    assert len(rl) == 1
    assert rl.iloc[0]["makespan_mean"] == 15.0
    assert rl.iloc[0]["energy_mean"] == 2.0
    heft = out[out["strategy"] == "heft"]
    assert heft.iloc[0]["makespan_mean"] == 8.0  # baseline untouched


def test_aggregate_rl_seeds_preserves_constant_mode_columns():
    df = pd.DataFrame(
        {
            "beta": [2.0, 2.0],
            "strategy": ["rl@rl_seed0", "rl@rl_seed1"],
            "makespan_mean": [10.0, 20.0],
        }
    )
    out = aggregate_rl_seeds(df)
    assert out.iloc[0]["beta"] == 2.0


def test_aggregate_rl_seeds_passthrough_without_rl():
    df = pd.DataFrame({"strategy": ["heft", "cpop"], "makespan_mean": [1.0, 2.0]})
    out = aggregate_rl_seeds(df)
    assert set(out["strategy"]) == {"heft", "cpop"}


def test_aggregate_rl_seeds_keeps_bool_column_as_bool():
    # The `failures` regime column is bool and constant within a mode; averaging it
    # would yield a float and a mixed-dtype column (Arrow can't serialize that).
    df = pd.DataFrame(
        {
            "failures": [False, False],
            "strategy": ["rl@rl_seed0", "rl@rl_seed1"],
            "makespan_mean": [10.0, 20.0],
        }
    )
    out = aggregate_rl_seeds(df)
    assert out["failures"].dtype == bool
    assert out.iloc[0]["failures"] is False or out.iloc[0]["failures"] == False  # noqa: E712


# --- ratio vs HEFT ---------------------------------------------------------


def test_relative_to_heft_divides_by_heft_row():
    df = pd.DataFrame(
        {
            "strategy": ["heft", "RL"],
            "makespan_mean": [10.0, 13.0],
            "energy_mean": [2.0, 1.6],
        }
    )
    out = relative_to_heft(df, ["makespan_mean", "energy_mean"])
    heft = out[out["strategy"] == "heft"].iloc[0]
    assert heft["makespan_mean"] == 1.0
    assert heft["energy_mean"] == 1.0
    rl = out[out["strategy"] == "RL"].iloc[0]
    assert rl["makespan_mean"] == 1.3
    assert abs(rl["energy_mean"] - 0.8) < 1e-9


def test_relative_to_heft_without_heft_returns_unchanged():
    df = pd.DataFrame({"strategy": ["RL"], "makespan_mean": [5.0]})
    out = relative_to_heft(df, ["makespan_mean"])
    assert out.iloc[0]["makespan_mean"] == 5.0


def test_relative_to_heft_guards_zero_baseline():
    df = pd.DataFrame({"strategy": ["heft", "RL"], "makespan_mean": [0.0, 5.0]})
    out = relative_to_heft(df, ["makespan_mean"])
    # zero baseline -> leave column untouched rather than produce inf/NaN
    assert out[out["strategy"] == "RL"].iloc[0]["makespan_mean"] == 5.0


def test_relative_to_heft_scales_std_by_same_baseline():
    df = pd.DataFrame(
        {
            "strategy": ["heft", "cpop"],
            "makespan_mean": [10.0, 20.0],
            "makespan_std": [1.0, 4.0],
        }
    )
    out = relative_to_heft(df, ["makespan_mean"])
    assert out["makespan_std"].tolist() == [0.1, 0.4]


def test_strategy_name():
    assert strategy_name("min_min") == "Min-Min"
    assert strategy_name("rl@rl_seed3") == "RL (seed 3)"
    assert strategy_name("RL") == "RL"


def _runs() -> pd.DataFrame:
    base = {"noise_std": 0.0, "beta": 5.0, "failures": False, "noise_seed": 0, "completed": True}
    rows = [
        ("synthetic:20:1", "heft", 10.0, 100.0),
        ("synthetic:20:1", "rl@rl_seed0", 20.0, 50.0),
        ("synthetic:20:1", "rl@rl_seed1", 5.0, 50.0),
        ("bench:blast", "heft", 1000.0, 1e6),
        ("bench:blast", "rl@rl_seed0", 1000.0, 2e6),
    ]
    return pd.DataFrame(
        [
            {**base, "dag_label": d, "strategy": s, "makespan": m, "energy": e, "load_balance": 0.5}
            for d, s, m, e in rows
        ]
    )


def test_paired_ratios_are_geometric_and_not_dominated_by_large_graphs():
    out = paired_ratios(_runs(), {"beta": 5.0}).set_index("strategy")
    assert out.loc["heft", "makespan_mean"] == pytest.approx(1.0)
    assert out.loc["RL", "makespan_mean"] == pytest.approx(1.0)  # gmean(2, 0.5, 1)
    assert out.loc["RL", "energy_mean"] == pytest.approx(0.5 ** (1 / 3))
    assert out.loc["RL", "pairs"] == 3


def test_paired_ratios_family_seeds_and_incomplete_runs():
    runs = _runs()
    out = paired_ratios(runs, family="synthetic", pool_rl=False).set_index("strategy")
    assert out.loc["rl@rl_seed0", "energy_mean"] == pytest.approx(0.5)
    assert set(out.index) == {"heft", "rl@rl_seed0", "rl@rl_seed1"}
    runs.loc[runs["dag_label"].eq("bench:blast") & runs["strategy"].eq("heft"), "completed"] = False
    assert paired_ratios(runs, family="bench").empty
    assert paired_ratios(pd.DataFrame({"strategy": ["heft"]})).empty
