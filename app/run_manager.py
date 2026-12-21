"""Detached-run lifecycle + live-progress helpers for the dashboard Run tab.

Pure logic only (no Streamlit, no core imports). Runs are launched detached so
they survive tab closure / WSL network drops; the status panel reconstructs
state purely from disk (the log file and the per-seed history CSV).
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import time

import yaml

from app.io_utils import find_column, load_csv

# Defaults used only when a config omits a key, so the UI never divides by zero
# or guesses a run length. The real values come from the selected config file.
_DEFAULT_EVAL_INTERVAL = 1
_DEFAULT_TOTAL_UPDATES = 0

# Exit codes of our own finished children, recorded when ``pid_alive`` reaps them.
_EXIT_CODES: dict[int, int] = {}


def _is_zombie(pid: int) -> bool:
    """True if ``pid`` is a zombie (exited but not yet reaped). Linux /proc only."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
            # state is the char after the closing ')' of the comm field.
            state = fh.read().rsplit(")", 1)[1].split()[0]
        return state in ("Z", "X", "x")
    except (OSError, IndexError):
        return False


def pid_alive(pid: int) -> bool:
    """True if a process with ``pid`` is still running.

    Detached runs are children of this process, so a finished one lingers as a
    zombie until reaped — which ``os.kill(pid, 0)`` would wrongly report as alive.
    We first reap our own finished children (non-blocking), then probe, then rule
    out a zombie (a run reparented to init after a Streamlit restart).
    """
    if pid <= 0:
        return False
    try:
        reaped, status = os.waitpid(pid, os.WNOHANG)
        if reaped == pid:
            _EXIT_CODES[pid] = os.waitstatus_to_exitcode(status)
            return False  # our child just exited; now reaped
    except (ChildProcessError, OSError):
        pass  # not our child (e.g. reconnected session) — fall through to probe
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists but owned by another user
    return not _is_zombie(pid)


def exit_code(pid: int) -> int | None:
    """Exit code of a finished run, or None if unknown (running / not our child)."""
    return _EXIT_CODES.get(pid)


def is_our_run(pid: int, script: str) -> bool:
    """True if ``pid`` is alive *and* really runs ``script`` (guards against PID reuse)."""
    if not pid_alive(pid):
        return False
    try:
        with open(f"/proc/{pid}/cmdline", encoding="utf-8", errors="replace") as fh:
            return script in fh.read()
    except OSError:
        return True  # no /proc (non-Linux): trust the liveness probe


def save_active_run(path: str, run: dict) -> None:
    """Persist the active run so the panel survives a page reload."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(run, fh, ensure_ascii=False, indent=2)


def load_active_run(path: str) -> dict | None:
    """Load a persisted run record (None if missing or malformed)."""
    try:
        with open(path, encoding="utf-8") as fh:
            run = json.load(fh)
    except (OSError, ValueError):
        return None
    required = {"pid", "kind", "log_path", "started_at", "total_updates", "eval_interval"}
    return run if isinstance(run, dict) and required <= run.keys() else None


def clear_active_run(path: str) -> None:
    """Forget the persisted run (no-op if there is none)."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def elapsed_seconds(started_at: float, log_path: str, alive: bool) -> int:
    """Run duration; once finished it is frozen at the last write to the log."""
    end = time.time()
    if not alive:
        try:
            end = os.path.getmtime(log_path)
        except OSError:
            pass
    return max(int(end - started_at), 0)


def fresh_history(csv_path: str, started_at: float) -> bool:
    """True if the history CSV was written by this run, not left over from a previous one."""
    try:
        return os.path.getmtime(csv_path) >= started_at
    except OSError:
        return False


def progress_fraction(rows: int, total_updates: int, eval_interval: int) -> float:
    """Fraction in [0, 1]: history rows over the expected number of eval points.

    ``total = ceil(total_updates / eval_interval)`` mirrors how the trainer emits
    one history row per eval. Guards a zero denominator (pre-config / bad config).
    """
    if total_updates <= 0 or eval_interval <= 0:
        return 0.0
    total = math.ceil(total_updates / eval_interval)
    if total <= 0:
        return 0.0
    return min(rows / total, 1.0)


def count_history_rows(csv_path: str) -> int:
    """Number of data rows in a history CSV (0 if missing/empty/malformed)."""
    return len(load_csv(csv_path))


def latest_metrics(csv_path: str) -> dict[str, float] | None:
    """Map the last history row to canonical metric keys, or None if unavailable."""
    df = load_csv(csv_path)
    if df.empty:
        return None
    last = df.iloc[-1]
    columns = list(df.columns)
    wanted = {
        "update": ["update", "step"],
        "mk/HEFT": ["mk_ratio", "makespan"],
        "en/HEFT": ["energy_ratio", "energy"],
        "rl_bal": ["rl_balance", "balance"],
        "entropy": ["entropy"],
    }
    out: dict[str, float] = {}
    for key, keywords in wanted.items():
        col = find_column(columns, keywords)
        if col is not None:
            try:
                out[key] = float(last[col])
            except (TypeError, ValueError):
                continue
    return out or None


def tail_file(path: str, n: int = 40) -> str:
    """Last ``n`` lines of a text file ("" if missing/unreadable)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except OSError:
        return ""
    return "".join(lines[-n:]).rstrip("\n")


def read_run_params(config_path: str) -> dict[str, int]:
    """Read ``total_updates`` and ``eval_interval`` from a config (no magic numbers)."""
    try:
        with open(config_path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    except (OSError, yaml.YAMLError):
        raw = {}
    eval_interval = int(raw.get("eval_interval", _DEFAULT_EVAL_INTERVAL) or _DEFAULT_EVAL_INTERVAL)
    total_updates = int(raw.get("total_updates", _DEFAULT_TOTAL_UPDATES) or _DEFAULT_TOTAL_UPDATES)
    return {
        "total_updates": total_updates,
        "eval_interval": max(eval_interval, 1),
    }


def launch_detached(cmd: list[str], log_path: str, cwd: str | None = None) -> int:
    """Start ``cmd`` detached (own session/process group), logging to ``log_path``.

    Returns the child PID. Does not wait — the caller polls liveness via the log
    and the history CSV. ``start_new_session=True`` lets us signal the whole group
    on stop and lets the run outlive the Streamlit session.
    """
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    log = open(log_path, "w", encoding="utf-8")  # closed by the child's lifetime
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return proc.pid


def stop_run(pid: int) -> None:
    """Terminate the detached run's whole process group (best effort)."""
    if pid <= 0:
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
