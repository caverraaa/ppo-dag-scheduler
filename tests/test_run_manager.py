"""Tests for app/run_manager.py — detached-run lifecycle and progress helpers.

No Streamlit and no browser: these cover only the pure/process helpers behind the
live status panel. Real subprocesses are used (mocking a process would test the
mock, not the behaviour).
"""

import os
import sys
import time

from app import run_manager
from app.run_manager import (
    count_history_rows,
    latest_metrics,
    launch_detached,
    pid_alive,
    progress_fraction,
    read_run_params,
    stop_run,
    tail_file,
)


def _wait_dead(pid: int, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline and pid_alive(pid):
        time.sleep(0.05)


# --- pid liveness ----------------------------------------------------------


def test_pid_alive_true_for_current_process():
    assert pid_alive(os.getpid()) is True


def test_pid_alive_false_for_finished_process():
    import subprocess

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    assert pid_alive(proc.pid) is False


# --- progress fraction -----------------------------------------------------


def test_progress_fraction_basic():
    # total = ceil(3000 / 50) = 60
    assert progress_fraction(0, 3000, 50) == 0.0
    assert progress_fraction(30, 3000, 50) == 0.5
    assert progress_fraction(60, 3000, 50) == 1.0


def test_progress_fraction_clamps_above_one():
    assert progress_fraction(100, 3000, 50) == 1.0


def test_progress_fraction_guards_zero_denominator():
    assert progress_fraction(5, 0, 0) == 0.0
    assert progress_fraction(5, 100, 0) == 0.0


# --- history reads ---------------------------------------------------------


def test_count_history_rows_counts_data_rows(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text("update,rl_balance\n0,0.1\n1,0.2\n")
    assert count_history_rows(str(p)) == 2


def test_count_history_rows_missing_is_zero(tmp_path):
    assert count_history_rows(str(tmp_path / "nope.csv")) == 0


def test_latest_metrics_maps_last_row(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text(
        "update,entropy,entropy_coef,mk_ratio_vs_heft,energy_ratio_vs_heft,rl_balance\n"
        "0,2.9,0.10,1.3,0.90,0.40\n"
        "50,2.5,0.08,1.1,0.85,0.50\n"
    )
    m = latest_metrics(str(p))
    assert m is not None
    assert m["update"] == 50
    assert m["mk/HEFT"] == 1.1
    assert m["en/HEFT"] == 0.85
    assert m["rl_bal"] == 0.5
    assert m["entropy"] == 2.5


def test_latest_metrics_missing_returns_none(tmp_path):
    assert latest_metrics(str(tmp_path / "nope.csv")) is None


# --- run params (read from config, no magic numbers) -----------------------


def test_read_run_params_reads_from_config(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("total_updates: 3000\neval_interval: 50\n")
    assert read_run_params(str(cfg)) == {"total_updates": 3000, "eval_interval": 50}


def test_read_run_params_guards_missing_eval_interval(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("seed: 0\n")
    params = read_run_params(str(cfg))
    assert params["eval_interval"] >= 1  # never zero -> no division-by-zero downstream


# --- file tail -------------------------------------------------------------


def test_tail_file_returns_last_n_lines(tmp_path):
    p = tmp_path / "l.log"
    p.write_text("\n".join(f"line{i}" for i in range(100)) + "\n")
    out = tail_file(str(p), n=10)
    lines = out.splitlines()
    assert lines[0] == "line90"
    assert lines[-1] == "line99"


def test_tail_file_missing_returns_empty(tmp_path):
    assert tail_file(str(tmp_path / "nope.log")) == ""


# --- launch / stop (real detached subprocesses) ----------------------------


def test_launch_detached_returns_pid_and_writes_log(tmp_path):
    log = tmp_path / "out.log"
    pid = launch_detached([sys.executable, "-c", "print('привіт')"], str(log), cwd=str(tmp_path))
    assert isinstance(pid, int) and pid > 0
    _wait_dead(pid)
    assert "привіт" in log.read_text(encoding="utf-8")


def test_stop_run_terminates_detached_process(tmp_path):
    log = tmp_path / "s.log"
    pid = launch_detached(
        [sys.executable, "-c", "import time; time.sleep(30)"], str(log), cwd=str(tmp_path)
    )
    assert pid_alive(pid)
    stop_run(pid)
    _wait_dead(pid)
    assert not pid_alive(pid)


# --- run persistence / exit status -----------------------------------------


def _wait_finished(pid: int) -> None:
    deadline = time.time() + 10
    while run_manager.pid_alive(pid) and time.time() < deadline:
        time.sleep(0.02)


def test_exit_code_reports_failure_of_finished_child(tmp_path):
    log = str(tmp_path / "x.log")
    pid = run_manager.launch_detached([sys.executable, "-c", "raise SystemExit(3)"], log)
    _wait_finished(pid)
    assert run_manager.exit_code(pid) == 3


def test_is_our_run_rejects_reused_pid():
    # Our own process is alive but is not running the given script.
    assert not run_manager.is_our_run(os.getpid(), "no_such_script_anywhere.py")


def test_active_run_round_trips_and_clears(tmp_path):
    path = str(tmp_path / "logs" / "active_run.json")
    run = {
        "pid": 1,
        "kind": "train",
        "log_path": "l",
        "started_at": 1.0,
        "total_updates": 10,
        "eval_interval": 5,
    }
    run_manager.save_active_run(path, run)
    assert run_manager.load_active_run(path) == run
    run_manager.clear_active_run(path)
    run_manager.clear_active_run(path)  # idempotent
    assert run_manager.load_active_run(path) is None


def test_load_active_run_rejects_malformed(tmp_path):
    path = tmp_path / "active_run.json"
    path.write_text("{broken")
    assert run_manager.load_active_run(str(path)) is None
    path.write_text('{"pid": 1}')
    assert run_manager.load_active_run(str(path)) is None


def test_fresh_history_ignores_csv_of_previous_run(tmp_path):
    csv = tmp_path / "h.csv"
    csv.write_text("update\n50\n")
    os.utime(csv, (1000, 1000))
    assert not run_manager.fresh_history(str(csv), started_at=2000)
    assert run_manager.fresh_history(str(csv), started_at=500)
    assert not run_manager.fresh_history(str(tmp_path / "none.csv"), started_at=0)


def test_elapsed_freezes_at_last_log_write_after_finish(tmp_path):
    log = tmp_path / "t.log"
    log.write_text("done")
    os.utime(log, (1042, 1042))
    assert run_manager.elapsed_seconds(1000, str(log), alive=False) == 42
    assert run_manager.elapsed_seconds(1000, str(log), alive=True) > 42
