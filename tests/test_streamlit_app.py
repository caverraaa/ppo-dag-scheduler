"""Tests for the pure-logic layer of the Streamlit dashboard (app/streamlit_app.py).

These cover only the decoupled helpers (YAML round-trip, fuzzy column matching,
CLI command construction, results discovery/loading). The ``st.*`` presentation
layer is not unit-tested; importing the module must not require Streamlit because
all Streamlit/altair imports are deferred into ``main()``.
"""

import os
import subprocess
import sys

import pandas as pd
import pytest
import yaml

from app import streamlit_app
from app.streamlit_app import (
    build_eval_command,
    build_train_command,
    discover_history_files,
    find_column,
    load_config,
    load_csv,
    load_history,
    save_config,
    to_yaml,
)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- launch context --------------------------------------------------------


def test_importable_when_only_app_dir_on_path():
    """`streamlit run app/streamlit_app.py` puts only app/ on sys.path, not the
    project root, so ``from app import ...`` must still resolve. Reproduce that
    sys.path exactly and import the script as a top-level module."""
    app_dir = os.path.join(_PROJECT_ROOT, "app")
    code = (
        "import os, sys\n"
        f"sys.path = [p for p in sys.path if os.path.abspath(p or '.') != {_PROJECT_ROOT!r}]\n"
        f"sys.path.insert(0, {app_dir!r})\n"
        "import streamlit_app\n"
        "assert hasattr(streamlit_app, 'main')\n"
        "print('OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=_PROJECT_ROOT
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


# --- YAML config round-trip ------------------------------------------------


def test_save_then_load_config_round_trips_nested(tmp_path):
    path = tmp_path / "cfg.yaml"
    data = {"w1": 1.0, "w2": 0.3, "eval": {"beta": [2.0, 5.0], "failures": [False, True]}}
    save_config(data, str(path))
    assert load_config(str(path)) == data


def test_to_yaml_is_parseable_and_preserves_data():
    import yaml

    data = {"n_tasks": 30, "beta": 5.0, "eval": {"noise_std": [0.0, 0.1]}}
    text = to_yaml(data)
    assert isinstance(text, str)
    assert yaml.safe_load(text) == data


# --- fuzzy column matching -------------------------------------------------


def test_find_column_matches_substring_case_insensitively():
    assert find_column(["Makespan_Mean", "energy_mean"], ["makespan"]) == "Makespan_Mean"


def test_find_column_respects_keyword_order():
    # "makespan" is the first keyword and a column matches it, so it wins over energy.
    assert find_column(["energy", "makespan"], ["makespan", "energy"]) == "makespan"


def test_find_column_returns_fallback_when_no_match():
    assert find_column(["a", "b"], ["makespan"], fallback="a") == "a"


def test_find_column_returns_none_when_no_match_and_no_fallback():
    assert find_column(["a", "b"], ["makespan"]) is None


# --- CLI command construction ---------------------------------------------


def test_build_train_command_has_config_before_subcommand_and_seed():
    cmd = build_train_command(
        "config.thesis.yaml", 3, python_exe="/venv/python", script="drl_scheduler.py"
    )
    assert cmd == [
        "/venv/python",
        "drl_scheduler.py",
        "--config",
        "config.thesis.yaml",
        "train",
        "--seed",
        "3",
    ]


def test_build_eval_command_uses_eval_subcommand():
    cmd = build_eval_command("config.yaml", python_exe="/venv/python", script="drl_scheduler.py")
    assert cmd == ["/venv/python", "drl_scheduler.py", "--config", "config.yaml", "eval"]


# --- results discovery and loading ----------------------------------------


def test_discover_history_files_parses_seeds_and_sorts_numerically(tmp_path):
    for seed in (10, 0, 2):
        (tmp_path / f"train_history_seed{seed}.csv").write_text("update\n0\n")
    (tmp_path / "eval_summary.csv").write_text("strategy\nheft\n")  # must be ignored
    out = discover_history_files(str(tmp_path))
    assert [seed for seed, _ in out] == [0, 2, 10]


def test_load_history_concatenates_with_seed_column(tmp_path):
    (tmp_path / "train_history_seed0.csv").write_text("update,rl_balance\n0,0.1\n1,0.2\n")
    (tmp_path / "train_history_seed4.csv").write_text("update,rl_balance\n0,0.3\n")
    df = load_history(str(tmp_path))
    assert len(df) == 3
    assert set(df["seed"]) == {0, 4}
    assert sorted(df[df["seed"] == 0]["rl_balance"]) == [0.1, 0.2]


def test_load_csv_missing_file_returns_empty_frame(tmp_path):
    df = load_csv(str(tmp_path / "nope.csv"))
    assert isinstance(df, pd.DataFrame)
    assert df.empty


def test_load_csv_reads_existing_file(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("a,b\n1,2\n")
    df = load_csv(str(path))
    assert list(df.columns) == ["a", "b"]
    assert df.iloc[0]["a"] == 1


# --- saving configs --------------------------------------------------------

_YAML = "# header\nlr: 0.0003  # step\nbeta: 5.0\n\neval:\n  beta: [2.0, 5.0]  # grid\n"


def test_update_yaml_text_keeps_comments_and_nested_keys():
    data = yaml.safe_load(_YAML) | {"lr": 0.001, "beta": 7.5}
    out = streamlit_app.update_yaml_text(_YAML, data)
    assert out == _YAML.replace("0.0003", "0.001").replace("beta: 5.0", "beta: 7.5")


def test_update_yaml_text_falls_back_to_dump_for_new_keys():
    data = yaml.safe_load(_YAML) | {"extra": 1}
    assert yaml.safe_load(streamlit_app.update_yaml_text(_YAML, data)) == data


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("config.custom.yaml", "config.custom.yaml"),
        ("config.custom", "config.custom.yaml"),
        (" my.yml ", "config.my.yaml"),
        ("", None),
        ("../config.yaml", None),
        ("/etc/config.yaml", None),
    ],
)
def test_normalize_config_name(raw, expected):
    assert streamlit_app.normalize_config_name(raw) == expected


def test_display_command_hides_interpreter_path():
    cmd = streamlit_app.build_train_command("config.yaml", 1, python_exe="/very/long/python")
    assert (
        streamlit_app.display_command(cmd)
        == "python drl_scheduler.py --config config.yaml train --seed 1"
    )


# --- app smoke test --------------------------------------------------------


def test_app_renders_and_keeps_schedule_across_reruns():
    """The whole page renders, and a built schedule survives an unrelated widget change."""
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(streamlit_app.__file__, default_timeout=120).run()
    assert not app.exception
    build = next(b for b in app.button if b.label == "Побудувати та запланувати")
    build.click().run()
    assert not app.exception and not app.error
    assert any(m.label == "Makespan" for m in app.metric)
    next(c for c in app.checkbox if c.label == "Відносно HEFT").uncheck().run()
    assert not app.exception
    assert any(m.label == "Makespan" for m in app.metric)
