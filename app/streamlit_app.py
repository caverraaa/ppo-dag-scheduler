"""Streamlit dashboard for the RL DAG scheduler thesis (UI in Ukrainian).

Presentation layer sitting on top of all layers. It talks to the system through:

1. Reading/writing YAML configuration files.
2. Running ``drl_scheduler.py`` via ``subprocess`` (train / eval).
3. Reading result CSVs from the ``results/`` directory.
4. Calling the core/dag_factory/strategies/scheduler public APIs *read-only* to
   build and schedule one concrete instance for the DAG+Gantt tab (see
   ``app/instance_viz.py``). It never modifies those layers.

All Streamlit/altair/matplotlib imports are deferred into ``main()``/render
helpers so the pure-logic helpers can be imported and unit-tested without them.
"""

from __future__ import annotations

import datetime as dt
import glob
import os
import re
import shlex
import socket
import sys
import time

import pandas as pd
import yaml

# `streamlit run app/streamlit_app.py` puts only this file's directory on
# sys.path, not the project root, so the `app` package would be unimportable.
# Ensure the project root is importable before importing the app package.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from app import analytics, instance_viz, run_manager  # noqa: E402
from app.io_utils import find_column, load_csv  # noqa: E402

# --------------------------------------------------------------------------
# Pure logic (decoupled, unit-tested in tests/test_streamlit_app.py)
# --------------------------------------------------------------------------

DEFAULT_CONFIG = "config.thesis.yaml"
SCHEDULER_SCRIPT = "drl_scheduler.py"
RESULTS_DIR = "results"
LOGS_DIR = "logs"
ACTIVE_RUN_FILE = os.path.join(LOGS_DIR, "active_run.json")
_HISTORY_RE = re.compile(r"train_history_seed(\d+)\.csv$")


def load_config(path: str) -> dict:
    """Parse a YAML config file into a dict. Raises if the file is missing."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def save_config(data: dict, path: str) -> None:
    """Write a dict back to a YAML file, preserving key order and block style."""
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True, default_flow_style=False)


def to_yaml(data: dict) -> str:
    """Render a config dict as a YAML string (for the live preview)."""
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False)


def update_yaml_text(source: str, updated: dict) -> str:
    """Apply changed top-level scalars to YAML text, keeping its comments and layout.

    Falls back to a plain dump when a line-wise edit cannot express the change.
    """
    original = yaml.safe_load(source) or {}
    text = source
    for key, value in updated.items():
        if key in original and original[key] == value:
            continue
        scalar = yaml.safe_dump({key: value}, allow_unicode=True).strip()
        pattern = rf"^{re.escape(str(key))}:[^#\n]*?(?=[ \t]*(?:#.*)?$)"
        text = re.sub(pattern, lambda _m, new=scalar: new, text, count=1, flags=re.MULTILINE)
    try:
        if yaml.safe_load(text) == updated:
            return text
    except yaml.YAMLError:
        pass
    return to_yaml(updated)


def save_config_like(source_path: str, updated: dict, path: str) -> None:
    """Save ``updated`` to ``path``, preserving the comments of ``source_path``."""
    with open(source_path, encoding="utf-8") as fh:
        text = update_yaml_text(fh.read(), updated)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def normalize_config_name(name: str) -> str | None:
    """Turn user input into a ``config*.yaml`` file name the dashboard can list.

    Returns None for names that are empty or point outside the project root.
    """
    name = name.strip()
    if not name or name != os.path.basename(name) or name.startswith("."):
        return None
    stem = re.sub(r"\.ya?ml$", "", name, flags=re.IGNORECASE)
    if not stem.startswith("config"):
        stem = f"config.{stem}"
    return f"{stem}.yaml"


def display_command(cmd: list[str]) -> str:
    """Command as the user would type it (``python ...`` instead of the absolute path)."""
    return shlex.join(["python", *cmd[1:]])


def build_train_command(
    config_path: str,
    seed: int,
    python_exe: str = sys.executable,
    script: str = SCHEDULER_SCRIPT,
) -> list[str]:
    """argv for ``python drl_scheduler.py --config <cfg> train --seed <seed>``.

    ``--config`` is a global option and must precede the ``train`` subcommand.
    """
    return [python_exe, script, "--config", config_path, "train", "--seed", str(seed)]


def build_eval_command(
    config_path: str,
    python_exe: str = sys.executable,
    script: str = SCHEDULER_SCRIPT,
) -> list[str]:
    """argv for ``python drl_scheduler.py --config <cfg> eval``."""
    return [python_exe, script, "--config", config_path, "eval"]


def discover_history_files(results_dir: str) -> list[tuple[int, str]]:
    """Find ``train_history_seed*.csv`` files; return (seed, path) sorted by seed."""
    found: list[tuple[int, str]] = []
    for path in glob.glob(os.path.join(results_dir, "train_history_seed*.csv")):
        match = _HISTORY_RE.search(os.path.basename(path))
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found, key=lambda item: item[0])


def load_history(results_dir: str) -> pd.DataFrame:
    """Concatenate all per-seed training histories, tagging each row with its seed."""
    frames: list[pd.DataFrame] = []
    for seed, path in discover_history_files(results_dir):
        df = load_csv(path)
        if not df.empty:
            df = df.copy()
            df["seed"] = seed
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --------------------------------------------------------------------------
# Presentation layer (Streamlit). Not unit-tested: requires a Streamlit runtime.
# --------------------------------------------------------------------------

# Editable scalar parameters: key -> (Ukrainian label, help tooltip).
_CONFIG_FIELDS: dict[str, tuple[str, str]] = {
    "n_tasks": ("Кількість задач (n_tasks)", "Розмір DAG для генерації під час навчання."),
    "n_nodes": ("Кількість вузлів (n_nodes)", "Кількість обчислювальних вузлів у кластері."),
    "beta": ("β — гетерогенність (beta)", "Відношення max/min швидкості між типами вузлів."),
    "noise_std": ("Шум оцінок (noise_std)", "Стандартне відхилення шуму тривалостей виконання."),
    "failure_rate": (
        "Інтенсивність відмов (failure_rate)",
        "Ймовірність відмови вузла за одиницю часу.",
    ),
    "w1": ("Вага makespan (w1)", "Вага критерію часу завершення у винагороді."),
    "w2": ("Вага енергії (w2)", "Вага критерію енергоспоживання у винагороді."),
    "w3": ("Вага балансу (w3)", "Вага термінального балансу навантаження у винагороді."),
    "entropy_coef": ("Коеф. ентропії — старт (entropy_coef)", "Початкове заохочення дослідження."),
    "entropy_coef_final": ("Коеф. ентропії — кінець", "Кінцеве значення відпалу ентропії."),
    "lr": ("Швидкість навчання (lr)", "Крок оптимізатора Adam."),
    "gae_lambda": ("GAE λ (gae_lambda)", "Параметр згладжування переваги (advantage)."),
    "total_updates": (
        "Кількість оновлень (total_updates)",
        "Тривалість навчання у PPO-оновленнях.",
    ),
    "rollout_episodes": ("Епізодів на оновлення", "Кількість епізодів у одному rollout."),
}


# Widget limits per field: (min, max, step). Keeps "+/-" useful (e.g. lr) and values valid.
_FIELD_LIMITS: dict[str, tuple[float | None, float | None, float]] = {
    "n_tasks": (2, None, 1),
    "n_nodes": (1, None, 1),
    "beta": (1.0, None, 0.5),
    "noise_std": (0.0, 1.0, 0.05),
    "failure_rate": (0.0, 1.0, 0.001),
    "w1": (0.0, None, 0.1),
    "w2": (0.0, None, 0.1),
    "w3": (0.0, None, 0.1),
    "entropy_coef": (0.0, None, 0.01),
    "entropy_coef_final": (0.0, None, 0.01),
    "lr": (0.0, None, 0.0001),
    "gae_lambda": (0.0, 1.0, 0.01),
    "total_updates": (1, None, 50),
    "rollout_episodes": (1, None, 1),
}


def _number_field(st, key: str, current: int | float, label: str, help_text: str) -> int | float:
    """Numeric input with per-field limits; never rejects a value already in the file."""
    kind = type(current)
    low, high, step = _FIELD_LIMITS.get(key, (None, None, 1 if kind is int else 0.1))
    value = st.number_input(
        label,
        min_value=None if low is None else kind(min(low, current)),
        max_value=None if high is None else kind(max(high, current)),
        value=current,
        step=kind(step),
        format="%d" if kind is int else "%g",
        help=help_text,
    )
    # Drop binary float noise accumulated by the +/- buttons (0.30000000000000004).
    return kind(value) if kind is int else float(f"{value:.10g}")


def _config_widgets(st, cfg: dict) -> dict:
    """Render an editable widget per known scalar field; return the updated config."""
    updated = dict(cfg)
    cols = st.columns(2)
    fields = [(k, v) for k, v in _CONFIG_FIELDS.items() if k in cfg]
    for idx, (key, (label, help_text)) in enumerate(fields):
        current = cfg[key]
        with cols[idx % 2]:
            if isinstance(current, bool):
                updated[key] = st.checkbox(label, value=current, help=help_text)
            elif isinstance(current, (int, float)):
                updated[key] = _number_field(st, key, current, label, help_text)
            else:
                updated[key] = st.text_input(label, value=str(current), help=help_text)
    return updated


def _notify(st, message: str) -> None:
    """Queue a toast that survives the rerun following an action."""
    st.session_state["_toast"] = message


def _tab_config(st) -> None:
    st.header("Конфігурація")
    available = sorted(glob.glob("config*.yaml"))
    if not available:
        st.warning("Не знайдено жодного файлу config*.yaml у поточній директорії.")
        return
    # A file just created via "Зберегти як…" becomes the selected one.
    created = st.session_state.pop("_created_config", None)
    if created in available:
        st.session_state["cfg_file"] = created
    elif st.session_state.get("cfg_file") not in available:
        st.session_state["cfg_file"] = (
            DEFAULT_CONFIG if DEFAULT_CONFIG in available else available[0]
        )
    chosen = st.selectbox("Файл конфігурації", available, key="cfg_file")

    try:
        cfg = load_config(chosen)
    except (OSError, yaml.YAMLError) as exc:
        st.error(f"Не вдалося прочитати «{chosen}»: {exc}")
        return

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Параметри")
        updated = _config_widgets(st, cfg)
    with right:
        st.subheader("Попередній перегляд YAML")
        # Fixed height: the preview scrolls instead of pushing the save buttons off screen.
        st.code(to_yaml(updated), language="yaml", height=572)

    save_col, name_col, saveas_col = st.columns([2, 2, 2], vertical_alignment="bottom")
    save = save_col.button("Зберегти", width="stretch", disabled=updated == cfg)
    new_name = name_col.text_input("Нова назва файлу", value="config.custom.yaml")
    save_as = saveas_col.button("Зберегти як…", width="stretch")
    if updated != cfg:
        st.caption(f"Є незбережені зміни: запуск використовує збережену версію «{chosen}».")

    target = chosen
    if save_as:
        target = normalize_config_name(new_name)
        if target is None:
            st.warning("Вкажіть назву файлу без шляху, наприклад config.custom.yaml.")
            return
    if save or save_as:
        try:
            save_config_like(chosen, updated, target)
        except OSError as exc:
            st.error(f"Помилка збереження: {exc}")
            return
        _notify(st, f"Збережено у «{target}».")
        st.session_state["_created_config"] = target
        st.rerun()


def _start_run(st, kind: str, config_path: str, seed: int | None = None) -> None:
    """Launch a detached train/eval run and record it in session_state."""
    if kind == "train":
        cmd = build_train_command(config_path, int(seed))
        log_path = os.path.join(LOGS_DIR, f"train_seed{int(seed)}.log")
        history_csv = os.path.join(RESULTS_DIR, f"train_history_seed{int(seed)}.csv")
    else:
        cmd = build_eval_command(config_path)
        log_path = os.path.join(LOGS_DIR, "eval.log")
        history_csv = None

    params = run_manager.read_run_params(config_path)
    try:
        pid = run_manager.launch_detached(cmd, log_path, cwd=os.getcwd())
    except OSError as exc:
        st.error(f"Не вдалося запустити процес: {exc}")
        return

    run = {
        "pid": pid,
        "kind": kind,
        "seed": seed,
        "log_path": log_path,
        "history_csv": history_csv,
        "started_at": time.time(),
        "total_updates": params["total_updates"],
        "eval_interval": params["eval_interval"],
        "cmd": cmd,
    }
    st.session_state["active_run"] = run
    run_manager.save_active_run(ACTIVE_RUN_FILE, run)
    st.session_state.pop("run_finished", None)
    if kind == "train":
        msg = f"Запущено (PID {pid}). Перша валідація — на оновленні {params['eval_interval']}."
    else:
        msg = f"Запущено оцінювання (PID {pid})."
    _notify(st, msg)
    st.rerun()


def _current_run(st) -> dict | None:
    """Active run of this session, or the persisted one after a page reload."""
    run = st.session_state.get("active_run")
    if run is None:
        run = run_manager.load_active_run(ACTIVE_RUN_FILE)
        if run is not None:
            st.session_state["active_run"] = run
    return run


def _forget_run(st) -> None:
    """Close the run panel and drop the persisted record."""
    run_manager.clear_active_run(ACTIVE_RUN_FILE)
    st.session_state.pop("active_run", None)
    st.session_state.pop("run_finished", None)


def _render_run_status(st, run: dict, alive: bool) -> None:
    """Render the live status of a run from disk (liveness, progress, metrics, log)."""
    elapsed = dt.timedelta(
        seconds=run_manager.elapsed_seconds(run["started_at"], run["log_path"], alive)
    )
    code = None if alive else run_manager.exit_code(run["pid"])
    failed = code not in (None, 0)
    status = "Виконується" if alive else ("Помилка" if failed else "Завершено")
    head = st.columns([2, 2, 1])
    head[0].metric("Статус", status)
    head[1].metric("Час виконання", str(elapsed))
    head[2].metric("PID", run["pid"])

    if run["kind"] == "train" and run["history_csv"]:
        # Until this run writes its first row, the CSV on disk belongs to a previous run.
        fresh = run_manager.fresh_history(run["history_csv"], run["started_at"])
        rows = run_manager.count_history_rows(run["history_csv"]) if fresh else 0
        total = run["total_updates"]
        interval = run["eval_interval"]
        if rows == 0:
            if alive:
                st.progress(0.0, text=f"Ініціалізація… перша валідація на оновленні {interval}")
        else:
            frac = run_manager.progress_fraction(rows, total, interval)
            st.progress(frac, text=f"Оновлення {min(rows * interval, total)} / {total}")
        metrics = run_manager.latest_metrics(run["history_csv"]) if fresh else None
        if metrics:
            mc = st.columns(5)
            mc[0].metric("Оновлення", int(metrics.get("update", 0)))
            shown = {
                "mk/HEFT": "Makespan / HEFT",
                "en/HEFT": "Енергія / HEFT",
                "rl_bal": "Баланс",
                "entropy": "Ентропія",
            }
            for col, (key, title) in zip(mc[1:], shown.items(), strict=True):
                value = metrics.get(key)
                col.metric(title, "—" if value is None else f"{value:.3f}")

    st.caption(f"Журнал: `{run['log_path']}`")
    log = run_manager.tail_file(run["log_path"], n=40) or "(порожньо)"
    st.code(log, language="text", height=260 if log.count("\n") > 8 else "content")

    if alive:
        if st.button("Зупинити", key="stop_run"):
            run_manager.stop_run(run["pid"])
            _forget_run(st)
            _notify(st, "Процес зупинено.")
            st.rerun()
    else:
        if failed:
            st.error(f"Процес завершився з помилкою (код {code}). Деталі — у журналі вище.")
        else:
            st.info("Процес завершено. Результати доступні на вкладці «Результати».")
        if st.button("Очистити панель", key="clear_run"):
            _forget_run(st)
            st.rerun()


def _launch_tensorboard(st, logdir: str = "runs", port: int = 6006) -> None:
    """Launch `tensorboard --logdir <logdir>` detached; show URL or a clear message."""
    import importlib.util

    url = f"http://localhost:{port}"
    with socket.socket() as probe:
        probe.settimeout(0.3)
        if probe.connect_ex(("localhost", port)) == 0:
            st.success(f"TensorBoard уже запущено: {url}")
            return
    if importlib.util.find_spec("tensorboard") is None:
        st.warning("TensorBoard не встановлено. Встановіть: `pip install tensorboard`.")
        return
    if not os.path.isdir(logdir) or not os.listdir(logdir):
        st.info(f"Каталог `{logdir}/` порожній — спершу натренуйте з `tensorboard: true`.")
        return
    cmd = [sys.executable, "-m", "tensorboard.main", "--logdir", logdir, "--port", str(port)]
    try:
        run_manager.launch_detached(cmd, os.path.join(LOGS_DIR, "tensorboard.log"), cwd=os.getcwd())
    except OSError as exc:
        st.error(f"Не вдалося запустити TensorBoard: {exc}")
        return
    st.success(f"TensorBoard запускається (кілька секунд): {url}")


def _tab_run(st) -> None:
    st.header("Запуск")
    available = sorted(glob.glob("config*.yaml"))
    if not available:
        st.warning("Немає файлів конфігурації для запуску.")
        return
    default_idx = available.index(DEFAULT_CONFIG) if DEFAULT_CONFIG in available else 0
    chosen = st.selectbox("Конфігурація для запуску", available, index=default_idx, key="run_cfg")

    run = _current_run(st)
    busy = bool(run) and run_manager.is_our_run(run["pid"], SCHEDULER_SCRIPT)
    ckpt_glob = "models/rl_seed*.pth"
    try:
        ckpt_glob = (load_config(chosen).get("eval") or {}).get("checkpoint_glob", ckpt_glob)
    except (OSError, yaml.YAMLError) as exc:
        st.error(f"Не вдалося прочитати «{chosen}»: {exc}")
        return

    # Both columns hold the same sequence of elements, so the two buttons stay level.
    train_col, eval_col = st.columns(2)
    with train_col:
        st.subheader("Навчання", help="Навчає одну модель і зберігає найкращий чекпойнт.")
        seed = int(st.number_input("Seed", min_value=0, value=0, step=1, key="train_seed"))
        st.caption("Команда (виконується автоматично):")
        st.code(display_command(build_train_command(chosen, seed)), language="bash")
        start_train = st.button("Запустити навчання (train)", width="stretch", disabled=busy)
    with eval_col:
        st.subheader(
            "Оцінювання",
            help="Запускає сітку оцінювання на збережених чекпойнтах і перезаписує "
            "results/eval_*.csv.",
        )
        n_ckpts = len(glob.glob(ckpt_glob))
        st.text_input("Збережені чекпойнти", f"{ckpt_glob} — знайдено: {n_ckpts}", disabled=True)
        st.caption("Команда (виконується автоматично):")
        st.code(display_command(build_eval_command(chosen)), language="bash")
        start_eval = st.button("Запустити оцінювання (eval)", width="stretch", disabled=busy)
    if busy:
        st.caption("Процес уже виконується — дочекайтеся завершення або зупиніть його нижче.")
    elif os.path.exists(os.path.join("models", f"rl_seed{seed}.pth")):
        st.warning(
            f"Для seed {seed} уже є навчена модель: нове навчання перезапише "
            f"models/rl_seed{seed}.pth та results/train_history_seed{seed}.csv."
        )
    if start_train:
        _start_run(st, "train", chosen, seed)
    if start_eval:
        _start_run(st, "eval", chosen)

    st.divider()
    st.subheader("TensorBoard")
    st.caption("Криві навчання, якщо тренування запускалося з `tensorboard: true`.")
    if st.button("Відкрити TensorBoard", key="open_tb"):
        _launch_tensorboard(st)

    if not run:
        return
    st.divider()
    st.subheader("Стан виконання")
    if st.session_state.get("run_finished"):
        # Process already finished: render once, no auto-refresh.
        _render_run_status(st, run, alive=False)
        return

    @st.fragment(run_every="2s")
    def _live_status() -> None:
        current = st.session_state.get("active_run")
        if not current:
            return
        alive = run_manager.is_our_run(current["pid"], SCHEDULER_SCRIPT)
        _render_run_status(st, current, alive)
        if not alive:
            # Stop the 2s refresh by promoting to the static branch above.
            st.session_state["run_finished"] = True
            st.rerun(scope="app")

    _live_status()


def _plot_learning_curves(st, alt, history: pd.DataFrame) -> None:
    metric_keywords = {
        "mk/HEFT (makespan)": ["mk_ratio", "makespan"],
        "en/HEFT (енергія)": ["energy_ratio", "energy"],
        "Баланс RL (rl_balance)": ["rl_balance", "balance"],
        "Ентропія (entropy)": ["entropy"],
    }
    x_col = find_column(history.columns, ["update", "step"], fallback=history.columns[0])
    available = {label: find_column(history.columns, kws) for label, kws in metric_keywords.items()}
    available = {label: col for label, col in available.items() if col}
    if not available:
        st.info("У файлах історії не знайдено впізнаваних метрик.")
        return
    label = st.selectbox("Метрика", list(available.keys()))
    y_col = available[label]
    chart = (
        alt.Chart(history)
        .mark_line()
        .encode(
            x=alt.X(f"{x_col}:Q", title="Оновлення політики"),
            y=alt.Y(f"{y_col}:Q", title=label),
            color=alt.Color("seed:N", title="Seed"),
            tooltip=["seed:N", f"{x_col}:Q", alt.Tooltip(f"{y_col}:Q", format=".3f")],
        )
    )
    if "/HEFT" in label:  # ratio metrics: show the HEFT level
        base = alt.Chart(pd.DataFrame({"y": [1.0]}))
        chart = chart + base.mark_rule(strokeDash=[6, 4], color="gray").encode(y="y:Q")
    st.altair_chart(chart.properties(height=380).interactive(), width="stretch")
    if "/HEFT" in label:
        st.caption("Пунктирна лінія — рівень HEFT = 1.")


def _pick_column(st, df: pd.DataFrame, keywords: list[str], label: str, key: str) -> str | None:
    """Auto-detect a column by keywords; fall back to a select-box if not found."""
    detected = find_column(df.columns, keywords)
    if detected is not None:
        return detected
    cols = list(df.columns)
    if not cols:
        return None
    return st.selectbox(label, cols, key=key)


_STRATEGY_COLORS = {
    "HEFT": "#f47230",
    "WSG": "#00b894",
    "Min-Min": "#f2a600",
    "CPOP": "#ee7fac",
    "Random": "#8a8a8a",
}


def _strategy_color(name: str) -> str:
    """Fixed colour per strategy (same palette as in the thesis figures); RL is blue."""
    return _STRATEGY_COLORS.get(name, "#257de0")


_GRAPH_FAMILIES = {"all": "усі", "synthetic": "синтетичні", "bench": "WfCommons"}
_MODE_TITLES = {
    "noise_std": "Шум тривалостей σ",
    "beta": "Гетерогенність β",
    "failures": "Відмови вузлів",
}


def _mode_option(value: object) -> str:
    """Show booleans as так/ні, numbers as is."""
    if isinstance(value, bool):
        return "так" if value else "ні"
    return f"{value:g}" if isinstance(value, float) else str(value)


def _plot_pareto(
    st,
    alt,
    df: pd.DataFrame,
    mk_col: str,
    en_col: str,
    strat_col: str,
    relative: bool,
) -> None:
    suffix = " / HEFT" if relative else ""
    names = list(dict.fromkeys(df[strat_col]))
    try:
        points = (
            alt.Chart(df)
            .mark_circle(size=110, opacity=0.75)
            .encode(
                # Not zero-based: the strategies differ by 10-20 %, zero would squash them.
                x=alt.X(
                    f"{mk_col}:Q",
                    title=f"Makespan{suffix}",
                    scale=alt.Scale(zero=False, padding=25),
                ),
                y=alt.Y(
                    f"{en_col}:Q", title=f"Енергія{suffix}", scale=alt.Scale(zero=False, padding=25)
                ),
                color=alt.Color(
                    f"{strat_col}:N",
                    title="Стратегія",
                    sort=names,
                    scale=alt.Scale(domain=names, range=[_strategy_color(n) for n in names]),
                ),
                tooltip=[
                    alt.Tooltip(f"{strat_col}:N", title="Стратегія"),
                    alt.Tooltip(f"{mk_col}:Q", title=f"Makespan{suffix}", format=".3f"),
                    alt.Tooltip(f"{en_col}:Q", title=f"Енергія{suffix}", format=".3f"),
                ],
            )
        )
        layers = [points]
        if relative:
            # In relative mode both axes are ratios vs HEFT, so HEFT sits at (1, 1).
            vline = (
                alt.Chart(pd.DataFrame({"x": [1.0]}))
                .mark_rule(strokeDash=[6, 4], color="gray")
                .encode(x="x:Q")
            )
            hline = (
                alt.Chart(pd.DataFrame({"y": [1.0]}))
                .mark_rule(strokeDash=[6, 4], color="gray")
                .encode(y="y:Q")
            )
            layers += [vline, hline]
        st.altair_chart(alt.layer(*layers).properties(height=420).interactive(), width="stretch")
        if relative:
            st.caption("Пунктирні лінії позначають базовий рівень HEFT = (1, 1).")
    except (ValueError, TypeError) as exc:
        st.error(f"Не вдалося побудувати діаграму Парето: {exc}")


def _tab_results(st, alt) -> None:
    st.header("Результати")

    st.subheader("Криві навчання")
    history = load_history(RESULTS_DIR)
    if history.empty:
        st.info("Не знайдено файлів train_history_seed*.csv у директорії results/.")
    else:
        _plot_learning_curves(st, alt, history)

    st.divider()
    st.subheader("Порівняння стратегій (eval_summary.csv)")
    summary = load_csv(os.path.join(RESULTS_DIR, "eval_summary.csv"))
    if summary.empty:
        st.info("Файл results/eval_summary.csv відсутній або порожній.")
        return

    # --- Mode (regime) filters -------------------------------------------
    modes = analytics.detect_mode_columns(summary)
    selections: dict[str, object] = {}
    if modes:
        mode_cols = st.columns(len(modes) + 1)
        for (axis, col), widget in zip(modes.items(), mode_cols, strict=False):
            options = sorted(summary[col].dropna().unique().tolist())
            with widget:
                selections[col] = st.selectbox(
                    _MODE_TITLES.get(axis, axis),
                    options,
                    key=f"mode_{axis}",
                    format_func=_mode_option,
                )
    else:
        mode_cols = st.columns(1)
    runs = load_csv(os.path.join(RESULTS_DIR, "eval_runs.csv"))
    family = mode_cols[-1].selectbox(
        "Набір графів",
        list(_GRAPH_FAMILIES),
        format_func=_GRAPH_FAMILIES.get,
        key="p_family",
        disabled=runs.empty or not st.session_state.get("p_relative", True),
        help="Діє в режимі «Відносно HEFT»: абсолютні значення зведено за всіма графами.",
    )

    opt_left, opt_mid, opt_right = st.columns(3)
    relative = opt_left.checkbox("Відносно HEFT", value=True, key="p_relative")
    show_seeds = opt_mid.checkbox("Показати RL за кожним seed", value=False)
    show_random = opt_right.checkbox(
        "Random на діаграмі Парето",
        value=False,
        help="Випадкова стратегія в кілька разів гірша за інші та розтягує масштаб діаграми.",
    )

    # --- Shape the data ---------------------------------------------------
    view = analytics.filter_by_mode(summary, selections) if selections else summary.copy()
    if not show_seeds:
        view = analytics.aggregate_rl_seeds(view)
    # Graph sizes differ by orders of magnitude: compare each run with HEFT on the same graph
    # (geometric mean) instead of dividing overall averages by each other.
    paired = (
        analytics.paired_ratios(runs, selections, family, pool_rl=not show_seeds)
        if relative
        else pd.DataFrame()
    )
    if not paired.empty:
        view = paired

    strat_col = _pick_column(
        st, view, ["strategy", "method", "algo"], "Колонка стратегії", "p_strat"
    )
    mk_col = _pick_column(st, view, ["makespan_mean", "makespan", "mk"], "Колонка makespan", "p_mk")
    en_col = _pick_column(st, view, ["energy_mean", "energy", "en"], "Колонка energy", "p_en")
    bal_col = find_column(view.columns, ["load_balance_mean", "load_balance", "balance"])

    value_cols = [c for c in (mk_col, en_col, bal_col) if c]
    display = analytics.relative_to_heft(view, value_cols) if relative and paired.empty else view
    if strat_col:
        display = display.assign(**{strat_col: display[strat_col].map(analytics.strategy_name)})

    # The regime is already fixed by the filters above, so its columns are redundant here.
    table = display.drop(columns=[c for c in selections if c in display.columns])
    floats = table.select_dtypes("float").columns
    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.3f") for c in floats},
    )
    if not paired.empty:
        st.caption(
            "Середнє геометричне відношень до HEFT на тому самому графі (HEFT = 1); "
            "pairs — кількість порівнянь."
        )
    elif relative:
        st.caption("Makespan, енергію та баланс (середнє і σ) подано відносно HEFT = 1.")

    st.divider()
    st.subheader("Діаграма Парето: makespan проти енергії")
    if mk_col and en_col and strat_col:
        points = display if show_random else display[display[strat_col] != "Random"]
        _plot_pareto(st, alt, points, mk_col, en_col, strat_col, relative)
    else:
        st.info("Не знайдено колонок makespan/energy/strategy для діаграми Парето.")


def _node_type_colors() -> dict:
    """Fixed CPU/GPU/FPGA/TPU colour legend for DAG task nodes."""
    from src.core.compute_node import NodeType

    return {
        NodeType.CPU: "#4C78A8",
        NodeType.GPU: "#F58518",
        NodeType.FPGA: "#54A24B",
        NodeType.TPU: "#B279A2",
    }


def _task_class_colors() -> dict:
    """Fixed task-class colour legend for Gantt bars."""
    from src.core.task import TaskClass

    return {
        TaskClass.DATA_PARALLEL: "#4C78A8",
        TaskClass.SEQUENTIAL: "#E45756",
        TaskClass.STREAMING: "#72B7B2",
    }


def _dag_figure(dag, type_map):
    """networkx+matplotlib DAG: nodes coloured by assigned NodeType, layered layout."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    from matplotlib.patches import Patch

    colors = _node_type_colors()
    g = nx.DiGraph()
    g.add_nodes_from(range(dag.n_tasks))
    g.add_edges_from(dag.edge_index())
    try:
        from networkx.drawing.nx_pydot import graphviz_layout

        pos = graphviz_layout(g, prog="dot")
    except Exception:  # noqa: BLE001 - any graphviz/pydot failure -> layered fallback
        for layer, generation in enumerate(nx.topological_generations(g)):
            for node in generation:
                g.nodes[node]["layer"] = layer
        pos = nx.multipartite_layout(g, subset_key="layer", align="horizontal")

    node_colors = [colors.get(type_map.get(n), "#BBBBBB") for n in g.nodes]
    # Wide layers (e.g. Blast: ~50 parallel tasks) need smaller nodes to stay readable.
    widest = max((len(gen) for gen in nx.topological_generations(g)), default=1)
    shrink = min(1.0, 14 / widest)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    nx.draw_networkx(
        g,
        pos,
        ax=ax,
        node_color=node_colors,
        node_size=600 * shrink**1.5,
        font_size=max(8 * shrink, 4),
        font_color="white",
        edge_color="#999999",
        arrows=True,
    )
    legend = [Patch(facecolor=c, label=t.value.upper()) for t, c in colors.items()]
    # Below the plot: inside the axes the legend used to cover graph nodes.
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False)
    ax.set_title("Граф залежностей (колір = призначений тип вузла)")
    ax.axis("off")
    fig.tight_layout()
    return fig


def _gantt_figure(segments, nodes):
    """matplotlib broken_barh: one row per node, bars coloured by task class."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = _task_class_colors()
    rows = [instance_viz.node_label(n) for n in sorted(nodes, key=lambda x: x.node_id)]
    row_of = {label: i for i, label in enumerate(rows)}

    fig, ax = plt.subplots(figsize=(9, 0.6 * len(rows) + 1.5))
    for seg in segments:
        y = row_of.get(seg.node_label)
        if y is None:
            continue
        ax.broken_barh(
            [(seg.start, max(seg.finish - seg.start, 1e-9))],
            (y - 0.4, 0.8),
            facecolors=colors.get(seg.task_class, "#BBBBBB"),
            edgecolor="black",
            linewidth=0.5,
        )
        ax.text(
            (seg.start + seg.finish) / 2.0,
            y,
            str(seg.task_id),
            va="center",
            ha="center",
            fontsize=7,
            color="white",
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_xlabel("Симульований час")
    ax.set_ylabel("Обчислювальний вузол")
    ax.set_title("Діаграма Ганта (колір = клас задачі)")
    legend = [Patch(facecolor=c, label=tc.value) for tc, c in colors.items()]
    # Below the plot: inside the axes the legend used to cover the bars.
    ax.legend(
        handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    return fig


def _show_figure(st, fig) -> None:
    """Render a matplotlib figure and release it (pyplot keeps figures alive otherwise)."""
    import matplotlib.pyplot as plt

    st.pyplot(fig)
    plt.close(fig)


def _percent_vs(value: float, baseline: float) -> str | None:
    """Signed difference to a baseline, e.g. ``+3.1 % до HEFT``."""
    if not baseline:
        return None
    return f"{(value / baseline - 1) * 100:+.1f} % до HEFT"


def _render_instance(st, result: dict) -> None:
    """Metrics, Gantt chart and DAG of the last computed schedule."""
    st.caption(f"Показано: {result['title']}")
    metrics, heft = result["metrics"], result["heft"]
    specs = (
        ("Makespan", "makespan", ".2f", "inverse"),
        ("Енергія", "energy", ".1f", "inverse"),
        ("Баланс навантаження", "load_balance", ".3f", "normal"),
    )
    for col, (title, key, fmt, direction) in zip(st.columns(3), specs, strict=True):
        delta = _percent_vs(metrics[key], heft[key]) if heft else None
        col.metric(title, format(metrics[key], fmt), delta=delta, delta_color=direction)
    if heft:
        st.caption(
            f"HEFT на цьому ж екземплярі: makespan {heft['makespan']:.2f}, "
            f"енергія {heft['energy']:.1f}, баланс {heft['load_balance']:.3f}."
        )
    st.divider()
    st.subheader("Діаграма Ганта")
    _show_figure(st, _gantt_figure(result["segments"], result["nodes"]))
    st.divider()
    st.subheader("Граф залежностей")
    _show_figure(st, _dag_figure(result["dag"], result["type_map"]))


def _tab_instance(st) -> None:
    import dataclasses

    st.header("Граф та розклад")
    configs = sorted(glob.glob("config*.yaml"))
    if not configs:
        st.warning("Немає файлів конфігурації.")
        return
    default_idx = configs.index(DEFAULT_CONFIG) if DEFAULT_CONFIG in configs else 0
    chosen_cfg = st.selectbox(
        "Конфігурація (значення за замовчуванням)", configs, index=default_idx, key="inst_cfg"
    )

    from src.utils.config import load_config as load_core_config

    try:
        core_cfg = load_core_config(chosen_cfg)
    except (OSError, KeyError, ValueError) as exc:
        st.error(f"Не вдалося прочитати конфігурацію: {exc}")
        return

    source = st.radio("Джерело DAG", ["Синтетичний", "Бенчмарк"], horizontal=True)
    seed = int(st.number_input("Seed", min_value=0, value=0, step=1, key="inst_seed"))
    bench_path: str | None = None
    n_tasks = core_cfg.n_tasks
    ccr = core_cfg.ccr
    beta = core_cfg.beta
    if source == "Синтетичний":
        c1, c2, c3 = st.columns(3)
        n_tasks = int(
            c1.number_input(
                "Кількість задач (n_tasks)", min_value=2, value=core_cfg.n_tasks, step=1
            )
        )
        beta = float(
            c2.number_input("Гетерогенність β (beta)", min_value=1.0, value=core_cfg.beta, step=0.5)
        )
        ccr = float(
            c3.number_input("Обмін / обчислення (ccr)", min_value=0.0, value=core_cfg.ccr, step=0.1)
        )
    else:
        benches = sorted(glob.glob("dag_benchmarks/*.json"))
        if not benches:
            st.warning("У dag_benchmarks/ немає файлів *.json.")
            return
        bench_path = st.selectbox("Бенчмарк", benches)

    strat_key = st.selectbox(
        "Стратегія",
        list(instance_viz.STRATEGY_LABELS),
        format_func=lambda k: instance_viz.STRATEGY_LABELS[k],
    )
    checkpoint: str | None = None
    if strat_key == "rl":
        ckpts = sorted(glob.glob("models/rl_seed*.pth"))
        if not ckpts:
            st.warning("Не знайдено чекпойнтів models/rl_seed*.pth.")
            return
        checkpoint = st.selectbox("Чекпойнт RL", ckpts)

    params = (chosen_cfg, source, seed, n_tasks, beta, ccr, bench_path, strat_key, checkpoint)
    if not st.button("Побудувати та запланувати", width="stretch"):
        # Keep the last schedule on screen across reruns (any widget change is a rerun).
        result = st.session_state.get("instance")
        if result:
            if result["params"] != params:
                st.info("Параметри змінено — натисніть кнопку, щоб оновити розклад.")
            _render_instance(st, result)
        return

    try:
        from src.dag_factory.factory import DAGFactory
        from src.env.cluster_factory import make_cluster
        from src.utils.seeding import make_rng

        if source == "Синтетичний":
            dag = DAGFactory.create(
                "synthetic",
                make_rng(seed),
                n_tasks=n_tasks,
                n_layers=core_cfg.n_layers,
                edge_prob=core_cfg.edge_prob,
                ccr=ccr,
            )
        else:
            recipe = os.path.basename(bench_path).split("_")[0]
            dag = DAGFactory.load_from_wfcommons(
                bench_path, make_rng(seed), recipe=recipe, config_path=chosen_cfg
            )
        nodes = make_cluster(make_rng(seed), core_cfg.n_nodes, beta)
        run_cfg = dataclasses.replace(
            core_cfg, noise_std=0.0, failure_rate=0.0, seed=seed, beta=beta
        )
        strategy = instance_viz.build_strategy(
            strat_key,
            w1=core_cfg.w1,
            w2=core_cfg.w2,
            rng=make_rng(seed),
            checkpoint=checkpoint,
            gnn_hidden=core_cfg.gnn_hidden,
            gnn_layers=core_cfg.gnn_layers,
        )
        schedule, _info, alive_ids, _secs = instance_viz.schedule_instance(
            run_cfg, dag, nodes, strategy
        )
        type_map = instance_viz.task_node_type_map(schedule, nodes)
        segments = instance_viz.gantt_segments(schedule, dag, nodes)
        metrics = instance_viz.instance_metrics(schedule, alive_ids)
    except Exception as exc:  # noqa: BLE001 - surface any core API mismatch to the UI
        st.error(f"Помилка під час планування: {type(exc).__name__}: {exc}")
        return

    h_metrics = None
    if strat_key != "heft":
        try:
            heft = instance_viz.build_strategy(
                "heft", w1=core_cfg.w1, w2=core_cfg.w2, rng=make_rng(seed)
            )
            h_sched, _, h_alive, _ = instance_viz.schedule_instance(run_cfg, dag, nodes, heft)
            h_metrics = instance_viz.instance_metrics(h_sched, h_alive)
        except Exception as exc:  # noqa: BLE001
            st.caption(f"(Довідковий HEFT недоступний: {exc})")

    if bench_path:
        origin = os.path.basename(bench_path)
    else:
        origin = f"синтетичний граф, {n_tasks} задач, β = {beta:g}, CCR = {ccr:g}"
    result = {
        "params": params,
        "title": f"{instance_viz.STRATEGY_LABELS[strat_key]} — {origin}, seed {seed}",
        "metrics": metrics,
        "heft": h_metrics,
        "segments": segments,
        "nodes": nodes,
        "dag": dag,
        "type_map": type_map,
    }
    st.session_state["instance"] = result
    _render_instance(st, result)


def main() -> None:
    import altair as alt
    import streamlit as st

    st.set_page_config(page_title="RL Планувальник — Дашборд", layout="wide")
    st.title("RL Планувальник DAG — дослідницький дашборд")
    st.caption(
        "Редагування YAML-конфігурацій, запуск навчання й оцінювання, візуалізація результатів."
    )
    if message := st.session_state.pop("_toast", None):
        st.toast(message)
    tab_cfg, tab_run, tab_res, tab_inst = st.tabs(
        ["Конфігурація", "Запуск", "Результати", "Граф та розклад"]
    )
    with tab_cfg:
        _tab_config(st)
    with tab_run:
        _tab_run(st)
    with tab_res:
        _tab_results(st, alt)
    with tab_inst:
        _tab_instance(st)


if __name__ == "__main__":
    main()
