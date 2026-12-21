"""Single-instance visualisation helpers for the dashboard's DAG+Gantt tab.

Layering: this is presentation code that *calls* the core/dag_factory/strategies/
scheduler public APIs read-only (allowed) and never modifies them. The pure
shaping helpers (schedule -> task→node-type map, schedule -> gantt segments) hold
no Streamlit/matplotlib dependency so they unit-test against a hand-built Schedule.
Heavy imports (torch, env, scheduler) are deferred into the functions that need
them, keeping module import light.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.core.compute_node import ComputeNode, NodeType
from src.core.dag import TaskDAG
from src.core.schedule import Schedule
from src.core.task import TaskClass
from src.strategies.base import BaseSchedulingStrategy
from src.utils.config import Config

# Strategy key -> Ukrainian display label (UI order).
STRATEGY_LABELS: dict[str, str] = {
    "heft": "HEFT",
    "cpop": "CPOP",
    "min_min": "Min-Min",
    "wsg": "Weighted-Sum-Greedy",
    "random": "Random",
    "rl": "RL (навчена політика)",
}


@dataclass(frozen=True)
class GanttSegment:
    """One task's bar on the Gantt: which node, when, and its task class."""

    node_id: int
    node_label: str
    task_id: int
    start: float
    finish: float
    task_class: TaskClass


def node_label(node: ComputeNode) -> str:
    """Human label like ``gpu#1`` for a compute node."""
    return f"{node.node_type.value}#{node.node_id}"


def task_node_type_map(schedule: Schedule, nodes: list[ComputeNode]) -> dict[int, NodeType]:
    """Map each scheduled task id to the NodeType it was assigned to."""
    type_by_id = {n.node_id: n.node_type for n in nodes}
    return {
        a.task_id: type_by_id[a.node_id] for a in schedule.assignments if a.node_id in type_by_id
    }


def gantt_segments(
    schedule: Schedule, dag: TaskDAG, nodes: list[ComputeNode]
) -> list[GanttSegment]:
    """Build Gantt bars from a finished schedule, sorted by (node, start time)."""
    label_by_id = {n.node_id: node_label(n) for n in nodes}
    segments = [
        GanttSegment(
            node_id=a.node_id,
            node_label=label_by_id.get(a.node_id, f"#{a.node_id}"),
            task_id=a.task_id,
            start=a.start,
            finish=a.finish,
            task_class=dag.task(a.task_id).task_class,
        )
        for a in schedule.assignments
    ]
    return sorted(segments, key=lambda s: (s.node_id, s.start))


def instance_metrics(schedule: Schedule, alive_ids: list[int]) -> dict[str, float]:
    """Makespan / total energy / load-balance index for one finished schedule."""
    return {
        "makespan": schedule.makespan(),
        "energy": schedule.total_energy,
        "load_balance": schedule.load_balance_index(alive_ids),
    }


def build_strategy(
    name: str,
    *,
    w1: float,
    w2: float,
    rng: np.random.Generator,
    checkpoint: str | None = None,
    gnn_hidden: int = 64,
    gnn_layers: int = 2,
) -> BaseSchedulingStrategy:
    """Construct a scheduling strategy by key, mirroring the eval baseline set."""
    from src.strategies.cpop import CPOPStrategy
    from src.strategies.heft import HEFTStrategy
    from src.strategies.min_min import MinMinStrategy
    from src.strategies.random_strategy import RandomStrategy
    from src.strategies.weighted_sum_greedy import WeightedSumGreedyStrategy

    if name == "heft":
        return HEFTStrategy()
    if name == "cpop":
        return CPOPStrategy()
    if name == "min_min":
        return MinMinStrategy()
    if name == "wsg":
        return WeightedSumGreedyStrategy(w1, w2)
    if name == "random":
        return RandomStrategy(rng)
    if name == "rl":
        if not checkpoint:
            raise ValueError("RL strategy requires a checkpoint path.")
        import torch

        from src.rl.gnn_encoder import GNNEncoder
        from src.rl.policy import TwoHeadPolicy
        from src.rl.rl_strategy import RLStrategy

        policy = TwoHeadPolicy(GNNEncoder(hidden=gnn_hidden, layers=gnn_layers), hidden=gnn_hidden)
        policy.load_state_dict(torch.load(checkpoint, weights_only=True))
        policy.eval()
        return RLStrategy(policy)
    raise ValueError(f"Unknown strategy: {name!r}")


def schedule_instance(
    cfg: Config,
    dag: TaskDAG,
    nodes: list[ComputeNode],
    strategy: BaseSchedulingStrategy,
) -> tuple[Schedule, dict, list[int], float]:
    """Run one DAG through one strategy via the real scheduler; reuse the eval path.

    Returns (schedule, info, alive_node_ids, predict_seconds). Drives the strategy
    through the identical ClusterEnv.step used by train/eval — the fairness invariant.
    """
    from src.env.cluster_env import ClusterEnv
    from src.eval.metrics import TimingStrategy
    from src.scheduler.task_scheduler import run_episode

    env = ClusterEnv(cfg)
    timed = TimingStrategy(strategy)
    schedule, info = run_episode(env, timed, dag=dag, nodes=nodes)
    alive_ids = [n.node_id for n in env.state.nodes if n.alive]
    return schedule, info, alive_ids, timed.predict_seconds
