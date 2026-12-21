"""Tests for app/instance_viz.py — single-instance DAG+Gantt data shaping.

Pure helpers are tested with a tiny hand-built Schedule (no browser, no plotting).
The orchestration helpers (build_strategy / schedule_instance) are exercised
against the *real* core scheduling path — no mocks — on a small synthetic DAG.
"""

import dataclasses

from app.instance_viz import (
    GanttSegment,
    build_strategy,
    gantt_segments,
    instance_metrics,
    node_label,
    schedule_instance,
    task_node_type_map,
)
from src.core.compute_node import ComputeNode, NodeType
from src.core.dag import TaskDAG
from src.core.schedule import Assignment, Schedule
from src.core.task import Task, TaskClass
from src.dag_factory.factory import DAGFactory
from src.env.cluster_factory import make_cluster
from src.utils.config import load_config
from src.utils.seeding import make_rng

_SPEEDS = {TaskClass.DATA_PARALLEL: 1.0, TaskClass.SEQUENTIAL: 1.0, TaskClass.STREAMING: 1.0}


def _two_nodes() -> list[ComputeNode]:
    return [
        ComputeNode(0, NodeType.CPU, dict(_SPEEDS), power_w=100.0, bandwidth=10.0),
        ComputeNode(1, NodeType.GPU, dict(_SPEEDS), power_w=300.0, bandwidth=10.0),
    ]


def _tiny_dag() -> TaskDAG:
    tasks = [
        Task(0, base_cost=1.0, mem_required=1.0, task_class=TaskClass.DATA_PARALLEL),
        Task(1, base_cost=2.0, mem_required=1.0, task_class=TaskClass.SEQUENTIAL),
    ]
    return TaskDAG(tasks, [(0, 1, 0.0)])


def _tiny_schedule() -> Schedule:
    sched = Schedule(n_nodes=2)
    sched.add(Assignment(task_id=0, node_id=0, start=0.0, finish=1.0), energy=5.0)
    sched.add(Assignment(task_id=1, node_id=1, start=1.0, finish=3.0), energy=10.0)
    return sched


# --- pure helpers ----------------------------------------------------------


def test_node_label_combines_type_and_id():
    assert node_label(_two_nodes()[1]) == "gpu#1"


def test_task_node_type_map_maps_each_task_to_assigned_node_type():
    out = task_node_type_map(_tiny_schedule(), _two_nodes())
    assert out == {0: NodeType.CPU, 1: NodeType.GPU}


def test_gantt_segments_carry_node_task_times_and_class():
    segs = gantt_segments(_tiny_schedule(), _tiny_dag(), _two_nodes())
    assert len(segs) == 2
    by_task = {s.task_id: s for s in segs}
    assert by_task[0] == GanttSegment(0, "cpu#0", 0, 0.0, 1.0, TaskClass.DATA_PARALLEL)
    assert by_task[1].node_label == "gpu#1"
    assert by_task[1].task_class == TaskClass.SEQUENTIAL
    assert by_task[1].start == 1.0 and by_task[1].finish == 3.0


def test_gantt_segments_sorted_by_node_then_start():
    segs = gantt_segments(_tiny_schedule(), _tiny_dag(), _two_nodes())
    assert [(s.node_id, s.start) for s in segs] == sorted((s.node_id, s.start) for s in segs)


def test_gantt_segments_empty_schedule():
    assert gantt_segments(Schedule(n_nodes=2), _tiny_dag(), _two_nodes()) == []


def test_instance_metrics_reports_makespan_energy_balance():
    sched = _tiny_schedule()
    m = instance_metrics(sched, alive_ids=[0, 1])
    assert m["makespan"] == 3.0
    assert m["energy"] == 15.0
    assert m["load_balance"] == sched.load_balance_index([0, 1])


# --- orchestration against the real core path ------------------------------


def test_build_strategy_returns_each_baseline_type():
    from src.strategies.cpop import CPOPStrategy
    from src.strategies.heft import HEFTStrategy
    from src.strategies.min_min import MinMinStrategy
    from src.strategies.random_strategy import RandomStrategy
    from src.strategies.weighted_sum_greedy import WeightedSumGreedyStrategy

    rng = make_rng(0)
    assert isinstance(build_strategy("heft", w1=1.0, w2=0.3, rng=rng), HEFTStrategy)
    assert isinstance(build_strategy("cpop", w1=1.0, w2=0.3, rng=rng), CPOPStrategy)
    assert isinstance(build_strategy("min_min", w1=1.0, w2=0.3, rng=rng), MinMinStrategy)
    assert isinstance(build_strategy("wsg", w1=1.0, w2=0.3, rng=rng), WeightedSumGreedyStrategy)
    assert isinstance(build_strategy("random", w1=1.0, w2=0.3, rng=rng), RandomStrategy)


def test_build_strategy_rejects_unknown_name():
    import pytest

    with pytest.raises(ValueError):
        build_strategy("bogus", w1=1.0, w2=0.3, rng=make_rng(0))


def test_schedule_instance_runs_real_heft_and_schedules_all_tasks():
    cfg = dataclasses.replace(
        load_config("config.thesis.yaml"), noise_std=0.0, failure_rate=0.0, seed=7
    )
    dag = DAGFactory.create(
        "synthetic",
        make_rng(7),
        n_tasks=12,
        n_layers=cfg.n_layers,
        edge_prob=cfg.edge_prob,
        ccr=cfg.ccr,
    )
    nodes = make_cluster(make_rng(7), cfg.n_nodes, cfg.beta)
    strategy = build_strategy("heft", w1=cfg.w1, w2=cfg.w2, rng=make_rng(7))
    schedule, info, alive_ids, predict_seconds = schedule_instance(cfg, dag, nodes, strategy)
    assert len(schedule.assignments) == dag.n_tasks
    assert schedule.makespan() > 0.0
    assert set(alive_ids) == {n.node_id for n in nodes}  # clean regime: all alive
    assert predict_seconds >= 0.0
    assert "m_ref" in info
