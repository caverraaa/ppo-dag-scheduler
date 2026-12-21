# SmartDAG Scheduler — Architecture & Technical Reference

> A reinforcement-learning scheduler for heterogeneous compute clusters, evaluated
> against classical list-scheduling heuristics on a multi-criteria objective
> (makespan + energy + load-balance). This document is the single source of truth
> for the system's structure and behaviour, written to be diagram-ready: every
> class, relationship, control flow, actor, and functional block below maps onto a
> UML class diagram, use-case diagram, sequence/activity diagram, or SADT/IDEF0
> chart.

---

## Table of Contents

1. [System Purpose & Scientific Framing](#1-system-purpose--scientific-framing)
2. [Technology Stack](#2-technology-stack)
3. [Layered Architecture & Package Dependencies](#3-layered-architecture--package-dependencies)
4. [Domain Model & Class Reference](#4-domain-model--class-reference)
5. [Class Relationship Matrix (for class diagrams)](#5-class-relationship-matrix-for-class-diagrams)
6. [Core Algorithms & Invariants](#6-core-algorithms--invariants)
7. [Dynamic Behaviour / Control Flow (for sequence & activity diagrams)](#7-dynamic-behaviour--control-flow-for-sequence--activity-diagrams)
8. [Actors & Use Cases (for use-case diagrams)](#8-actors--use-cases-for-use-case-diagrams)
9. [Functional Decomposition — SADT / IDEF0](#9-functional-decomposition--sadt--idef0)
10. [Dashboard (Presentation Layer) Architecture](#10-dashboard-presentation-layer-architecture)
11. [Configuration Reference](#11-configuration-reference)
12. [Artifacts, File Layout & CLI](#12-artifacts-file-layout--cli)
13. [Testing Strategy](#13-testing-strategy)
14. [Empirical Findings (context)](#14-empirical-findings-context)

---

## 1. System Purpose & Scientific Framing

The system schedules a **DAG of tasks** onto a **heterogeneous cluster** of compute
nodes (CPU / GPU / FPGA / TPU), choosing, at each decision point, *which ready task*
to place on *which alive node*. It exists to test one thesis claim:

> A from-scratch PPO agent with a GraphSAGE encoder and a two-head autoregressive
> policy can match or beat classical heuristics (HEFT, CPOP, Min-Min) on a
> **multi-criteria** objective — minimise makespan **and** energy while keeping load
> balanced — and remain robust under estimation noise and node failures.

Three families of scheduler are compared **through an identical simulator** (the
fairness invariant):

- **Heuristics** — HEFT, CPOP, Min-Min (time-only, energy-blind).
- **Weighted-Sum-Greedy (WSG)** — a myopic greedy minimising the *exact* objective
  the RL agent is rewarded on. The scientific control isolating "RL learns" from "RL
  only wins because heuristics ignore energy".
- **RL** — the trained PPO policy.
- **Random** — the sanity-floor baseline.

The objective per assignment is the normalised weighted sum
`w1·Δmakespan/M_ref + w2·Δenergy/E_ref`, with a terminal `+w3·load_balance` bonus.

---

## 2. Technology Stack

| Concern | Choice |
|---|---|
| Language | Python 3.12 |
| Numerics | numpy, scipy (Wilcoxon) |
| Graph | networkx (DAG), torch_geometric `SAGEConv` (GNN) |
| Deep learning | PyTorch (from-scratch PPO, no SB3) |
| Data | pandas (history/eval CSVs) |
| Config | PyYAML (typed frozen dataclasses) |
| Dashboard | Streamlit, Altair (charts), matplotlib (DAG+Gantt) |
| Optional | tensorboard (gated training curves) |
| Tooling | pytest, ruff, black |

Two entry points: **`drl_scheduler.py`** (train/eval CLI) and
**`app/streamlit_app.py`** (dashboard).

---

## 3. Layered Architecture & Package Dependencies

Dependencies point **downward only**; no upward/back-dependencies exist. This is the
package/component-diagram backbone.

```
┌──────────────────────────────────────────────────────────────────────┐
│  PRESENTATION  app/                                                    │
│  streamlit_app · io_utils · run_manager · analytics · instance_viz     │
│  (reads CSV/YAML, runs CLI via subprocess, calls core read-only)       │
└───────────────┬───────────────────────────────┬──────────────────────┘
                │ subprocess / file IO           │ read-only API calls
                ▼                                 ▼
┌──────────────────────────────┐   ┌──────────────────────────────────────┐
│  CLI  drl_scheduler.py        │   │  EVALUATION  src/eval/                │
│  cmd_train · cmd_eval · main  │──▶│  evaluate · metrics · significance ·  │
└───────────────┬──────────────┘   │  eval_config                          │
                │                   └───────────────┬──────────────────────┘
                ▼                                   │
┌──────────────────────────────┐                   │
│  RL  src/rl/                  │                   │
│  ppo_trainer · policy ·       │                   │
│  gnn_encoder · rollout_buffer │                   │
│  obs_tensors · rl_strategy    │                   │
└───────────────┬──────────────┘                   │
                │                                   │
                ▼                                   ▼
┌──────────────────────────────┐   ┌──────────────────────────────────────┐
│  SCHEDULER  src/scheduler/    │   │  STRATEGIES  src/strategies/          │
│  task_scheduler (run_episode) │──▶│  base · heft · cpop · min_min ·       │
│  system_monitor               │   │  weighted_sum_greedy · random · ranking│
└───────────────┬──────────────┘   └───────────────┬──────────────────────┘
                │                                   │
                ▼                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│  ENV  src/env/                                                          │
│  cluster_env · placement · cost_model · observation · cluster_factory   │
└───────────────┬──────────────────────────────┬───────────────────────┘
                │                               │
                ▼                               ▼
┌──────────────────────────────┐   ┌──────────────────────────────────────┐
│  DAG FACTORY  src/dag_factory/│   │  CORE (domain)  src/core/             │
│  factory · synthetic ·        │──▶│  task · compute_node · dag · schedule │
│  wfcommons_adapter/classes/cfg│   └──────────────────────────────────────┘
└──────────────────────────────┘
            ▲
            │ shared
┌──────────────────────────────────────────────────────────────────────┐
│  UTILS  src/utils/  config · seeding · normalization                    │
└──────────────────────────────────────────────────────────────────────┘
```

**Layer responsibilities**

| Layer | Package | Responsibility |
|---|---|---|
| Core (domain) | `src/core` | Immutable domain entities: Task, ComputeNode, TaskDAG, Schedule. No behaviour beyond structure + integral metrics. |
| Utils | `src/utils` | Typed config, isolated RNG streams, normalization helpers. |
| DAG Factory | `src/dag_factory` | Build `TaskDAG`s from synthetic generators or WfCommons JSON. |
| Env | `src/env` | Simulator: cost arithmetic, placement objective, observation builder, Gymnasium-style `ClusterEnv`, cluster generation. |
| Strategies | `src/strategies` | Heuristic + greedy decision policies behind one interface. |
| Scheduler | `src/scheduler` | The single decision-point loop (`run_episode`) + failure Observer. |
| RL | `src/rl` | GNN encoder, two-head policy, rollout buffer, PPO trainer, policy→strategy adapter. |
| Eval | `src/eval` | Regime-grid runner, metrics, paired significance, typed eval config. |
| CLI | `drl_scheduler.py` | Orchestration of train/eval. |
| Presentation | `app/` | Streamlit dashboard; pure helpers + thin UI. |

---

## 4. Domain Model & Class Reference

Notation: `‹frozen dataclass›`, `‹dataclass›`, `‹Enum›`, `‹ABC›`, `‹nn.Module›`,
`‹class›`. Method signatures are exact.

### 4.1 Core domain (`src/core`)

#### `TaskClass` ‹Enum›
Values: `DATA_PARALLEL = "data_parallel"`, `SEQUENTIAL = "sequential"`,
`STREAMING = "streaming"`.

#### `Task` ‹frozen dataclass›
| Field | Type |
|---|---|
| `id` | `int` (must equal index 0..N-1) |
| `base_cost` | `float` |
| `mem_required` | `float` |
| `task_class` | `TaskClass` |

#### `NodeType` ‹Enum›
Values: `CPU="cpu"`, `GPU="gpu"`, `FPGA="fpga"`, `TPU="tpu"`.

#### `ComputeNode` ‹dataclass›
| Field | Type | Default |
|---|---|---|
| `node_id` | `int` | — |
| `node_type` | `NodeType` | — |
| `speed_by_class` | `dict[TaskClass, float]` | — |
| `power_w` | `float` | — |
| `bandwidth` | `float` | — |
| `free_at_time` | `float` | `0.0` |
| `alive` | `bool` | `True` |

Methods: `speed(task_class) -> float`; `reset() -> None` (idle + alive).

#### `TaskDAG` ‹class› — typed wrapper over `networkx.DiGraph`
- `__init__(tasks: list[Task], edges: list[tuple[int,int,float]])` — validates ids
  are exactly `0..N-1`, that the graph is acyclic; precomputes `b_level`/`t_level`.
- Private: `_g: nx.DiGraph` (node attr `task`, edge attr `data`), `_b_level`,
  `_t_level: dict[int,float]`.
- Property: `n_tasks: int`.
- Methods: `task(tid)->Task`, `predecessors(tid)->list[int]`,
  `successors(tid)->list[int]`, `out_degree(tid)->int`, `out_data(tid)->float`,
  `edge_data(src,dst)->float`, `ready_set(scheduled:set[int])->list[int]`,
  `longest_path_length(node_weight, edge_weight)->float`, `b_level(tid)`,
  `t_level(tid)`, `critical_path_length()->float`, `edge_index()->list[tuple[int,int]]`.

#### `Assignment` ‹frozen dataclass›
`task_id:int, node_id:int, start:float, finish:float`.

#### `Schedule` ‹dataclass›
| Field | Type | Default |
|---|---|---|
| `n_nodes` | `int` | — |
| `assignments` | `list[Assignment]` | `[]` |
| `total_energy` | `float` | `0.0` |

Methods: `add(assignment, energy)`, `makespan()->float`,
`busy_time_by_node()->dict[int,float]`,
`load_balance_index(alive_node_ids)->float` (= `1 - CV(busy time)`, clamped [0,1]).

### 4.2 Environment (`src/env`)

#### `ClusterState` ‹dataclass› (`placement.py`)
`nodes:list[ComputeNode]`, `dag:TaskDAG`, `task_finish:dict[int,float]`,
`task_node:dict[int,int]`, `m_ref:float`, `e_ref:float`, `sim_time=0.0`,
`failure_times:dict[int,float]`, `noise_eps:dict[int,float]`. The live mutable
simulation state.

#### `CostComponents` ‹frozen dataclass›
`d_makespan_norm:float, d_energy_norm:float`.

#### `placement.py` — pure objective functions
- `horizon(nodes) -> float` — max `free_at_time` (includes dead nodes' committed work).
- `earliest_start_finish(task, node, state) -> (start, finish)` — append-only EFT;
  requires all predecessors present in `state.task_finish`.
- `weighted_cost(task, node, state) -> CostComponents` — normalised Δhorizon and
  Δenergy; side-effect-free. **This is the one objective evaluator both the env
  reward and WSG use.**

#### `cost_model.py` — stateless arithmetic
- `exec_time(task, node) = task.base_cost / node.speed(task.task_class)`.
- `energy(task, node) = node.power_w * exec_time(task, node)`.
- `comm_time(data_volume, bandwidth, latency=0.0) = data_volume/bandwidth + latency`.
- `make_speed_table(rng, beta) -> dict[NodeType, dict[TaskClass, float]]` — affinity
  profiles scaled so max/min speed ratio ≈ `beta`. Const `_AFFINITY`.

#### `cluster_factory.py`
- `make_cluster(rng, n_nodes, beta) -> list[ComputeNode]` — cycles node types
  `[CPU,GPU,FPGA,TPU]`, draws TDP per type (`_TDP_RANGE`) and bandwidth.

#### `Observation` ‹dataclass› (`observation.py`)
`task_features:np.ndarray[n,15]`, `node_features:np.ndarray[m,9]`,
`globals:np.ndarray[2]`, `edge_index:np.ndarray[2,E]`, `ready_mask:np.ndarray[n] bool`,
`alive_mask:np.ndarray[m] bool`, `nodes:list[ComputeNode]`.
- `build_observation(state, scheduled, current_makespan) -> Observation` — assembles
  normalised features. Task feature columns (15): base_cost, per-type cost (CPU/GPU/
  FPGA/TPU), mem, done, ready, blocked, scheduled, unsched_preds, b_level, t_level,
  out_degree, out_data. Node feature columns (9): one-hot type ×4, free_rel, util,
  power, speed, alive.

#### `ClusterEnv` ‹class› — Gymnasium-style simulator
- `__init__(config: Config)` → `self.config`, `self._rng`, `self.state`,
  `self.schedule`, `self.scheduled:set[int]`.
- `reset(dag=None, nodes=None) -> (Observation, info)` — builds default DAG/cluster
  if absent, resets nodes, computes `m_ref`/`e_ref`, derives per-instance noise &
  failure RNG streams, instantiates `ClusterState` + `Schedule`.
- `step(action:(task_id,node_id)) -> (Observation, reward, done, info)` — validates
  the action, plans on **nominal** cost, reveals **actual** (noisy) duration at
  commit, applies failure logic, computes reward.
- Static: `_instance_signature(dag,nodes)->int` (crc32, keys the calendar),
  `_compute_m_ref`, `_compute_e_ref`.

### 4.3 Strategies (`src/strategies`)

#### `BaseSchedulingStrategy` ‹ABC›
`predict(ready: list[int], state: ClusterState) -> tuple[int,int]` — returns
`(task_id, node_id)`; node must be alive. All strategies implement this one method.

| Class | State | `predict` logic |
|---|---|---|
| `HEFTStrategy` | `_rank_cache: WeakKeyDictionary[TaskDAG, dict]` | task = max upward-rank; node = EFT-minimising alive node |
| `CPOPStrategy` | `_cache: WeakKeyDictionary[TaskDAG, (priority, cp_set, cp_proc)]` | task = max (up+down rank); CP tasks bound to critical-path processor, else EFT fallback |
| `MinMinStrategy` | — | globally smallest finish over all (ready task, alive node) |
| `WeightedSumGreedyStrategy` | `_w1, _w2` | argmin `w1·Δmk_norm + w2·Δen_norm` via `weighted_cost` |
| `RandomStrategy` | `_rng` | uniform random ready task × alive node |
| `RLStrategy` (in `src/rl`) | `_policy: TwoHeadPolicy` | `policy.act_greedy(obs)` |

#### `ranking.py` — shared HEFT/CPOP priorities
`mean_exec(dag,tid,nodes)`, `mean_comm(dag,src,dst,nodes)`,
`upward_rank(dag,nodes)->dict[int,float]`, `downward_rank(dag,nodes)->dict[int,float]`.
`cpop.py` adds `critical_path_set(up,down)->set[int]`,
`critical_path_processor(dag,cp,nodes)->int`.

### 4.4 Scheduler (`src/scheduler`)

#### `run_episode(env, strategy, dag=None, nodes=None, monitor=None) -> (Schedule, info)`
The **single decision-point loop** every strategy is driven through (fairness
invariant): reset → while not done → `monitor.check` → break on deadlock → compute
`ready_set` → `strategy.predict` → `env.step`.

#### `SystemMonitor` ‹class› — Observer
- `subscribe(callback: Callable[[ClusterState], None])`
- `check(state) -> list[int]` — node ids that newly died since last call; notifies
  subscribers. `_subscribers`, `_seen_dead:set[int]`.

### 4.5 RL (`src/rl`)

#### `_BiSAGELayer` ‹nn.Module›
Two `SAGEConv` streams (forward + reversed edge_index) concatenated and projected →
bidirectional message passing. `forward(x, edge_index) -> Tensor`.

#### `GNNEncoder` ‹nn.Module›
- `__init__(task_in=15, node_in=9, hidden=64, layers=2)` → `input_proj:Linear`,
  `layers:ModuleList[_BiSAGELayer]`, `node_mlp:Sequential`.
- `forward(task_features, edge_index, node_features) -> (h, g, n_emb, c)` where
  `h`=per-task embeddings, `g`=mean-pooled graph embedding, `n_emb`=per-node
  embeddings, `c`=mean-pooled cluster embedding.

#### `ObsTensors` ‹dataclass› (`obs_tensors.py`)
Torch mirror of `Observation` (task/node features, edge_index, globals, masks).
`obs_to_tensors(obs) -> ObsTensors`.

#### `TwoHeadPolicy` ‹nn.Module›
Autoregressive `π(a) = π(task|s)·π(node|s,task)` + critic.
- `__init__(encoder:GNNEncoder, hidden=64, glob_in=2)` → `head_task`, `head_node`,
  `critic` (ctx = `[g, c, globals]`, dim `2·hidden+glob_in`).
- `encode(t)->(h,n_emb,ctx)`; `task_logits(h,ctx,ready_mask)` (masked −inf);
  `node_logits(h_tau,n_emb,ctx,alive_mask)`; `value(ctx)`.
- `act_from_tensors(t)->((task,node), log_prob, value)` (sampling);
  `act(obs)`; `act_greedy(obs)->(task,node)` (argmax, used by `RLStrategy`).
- `evaluate_tensors(t,task_id,node_id)->(log_prob, entropy, value)`;
  `evaluate_action(obs,…)`.

#### `Transition` ‹dataclass› & `RolloutBuffer` ‹class›
`Transition(obs:ObsTensors, task_id, node_id, log_prob, value, reward, done)`.
`RolloutBuffer`: `transitions`, `advantages`, `returns`; `add(...)`, `__len__`,
`compute_gae(gamma=1.0, lam=0.95)` (requires last `done=True`), `clear()`.

#### `PPOTrainer` ‹class›
- `__init__(policy:TwoHeadPolicy, config:Config)` → `optimizer:Adam`,
  `_global_update`, `_tb`, `_tb_disabled`.
- `current_entropy_coef() -> float` — linear anneal start→final over `total_updates`.
- `update(buffer) -> dict` — clipped PPO loss + value + entropy; returns
  `{policy_loss, value_loss, entropy, total_loss, entropy_coef}`.
- `collect_rollouts(env, n_episodes, dag=None, nodes=None) -> RolloutBuffer`.
- `train(env, n_updates, dag=None, nodes=None) -> list[dict]` (adds `mean_reward`).
- `evaluate_vs_heft(env, instances) -> {rl_makespan, heft_makespan}`.
- `save_checkpoint(path)`, `load_checkpoint(path)`.
- **Optional TB (gated):** `log_scalars(step, scalars)` (lazy `SummaryWriter`,
  no-op when `config.tensorboard` off, self-disables if package missing),
  `close()`.

### 4.6 DAG Factory (`src/dag_factory`)

- `DAGFactory` ‹class›: `create(source, rng, **params) -> TaskDAG`
  (source ∈ {`"synthetic"`, `"wfcommons"`});
  `load_from_wfcommons(path, rng, recipe=None, config_path="config.yaml") -> TaskDAG`.
- `generate_synthetic(rng, n_tasks, n_layers, edge_prob, ccr) -> TaskDAG` —
  layered random DAG (edges only earlier→later layer ⇒ acyclic), log-normal
  `base_cost`, edge volumes scaled so total comm ≈ `ccr · total compute`.
- `parse_wfformat(doc, rng, params:WfcommonsParams, recipe=None) -> TaskDAG` — parses
  WfFormat JSON; topo-sorts to assign ids `0..N-1`; maps task names→`TaskClass` via
  recipe tables; edge volume from shared files.
- `wfcommons_classes.py`: `abstract_name`, `stable_hash`, `RECIPE_TABLES`,
  `infer_recipe`, `assign_task_class`.
- `WfcommonsParams` ‹frozen dataclass› + `load_wfcommons_params(path)`.

### 4.7 Evaluation (`src/eval`)

- `EvalConfig` ‹frozen dataclass›: `noise_std:list[float]`, `beta:list[float]`,
  `failure_rate:float`, `failures:list[bool]`, `n_dags:int`, `dag_sizes:list[int]`,
  `n_nodes:int`, `noise_seeds:list[int]`, `dag_seed_base:int`, `benchmark_dir:str`,
  `checkpoint_glob:str`, `results_dir:str`. + `load_eval_config(path)`.
- `evaluate.py`: `build_dags`, `load_checkpoints`, `build_strategies`,
  `run_grid(eval_cfg, base_cfg, checkpoints) -> DataFrame`, `summarize`,
  `compare_significance`, `write_results`, `print_tables`.
- `metrics.py`: `utilisation`, `slr`, `speedup`,
  `compute_run_metrics(schedule, info, dag, nodes, alive_ids, predict_seconds)->dict`,
  and `TimingStrategy(BaseSchedulingStrategy)` (decorator accumulating `predict`
  wall-time).
- `significance.py`: `paired_wilcoxon(a,b)->(stat,p)`.

### 4.8 Utils (`src/utils`)
- `Config` ‹frozen dataclass› (see [§11](#11-configuration-reference)) + `load_config`.
- `make_rng(seed)`, `derive_rng(seed, salt)` — isolated numpy generators.
- `safe_div(value, ref, eps=1e-8)`.

---

## 5. Class Relationship Matrix (for class diagrams)

**Inheritance (`▷`)** — all realise one interface:

```
BaseSchedulingStrategy (ABC)
   ▲   ▲   ▲   ▲   ▲   ▲   ▲
   │   │   │   │   │   │   └ TimingStrategy        (decorator: wraps an inner strategy)
   │   │   │   │   │   └──── RLStrategy            (holds TwoHeadPolicy)
   │   │   │   │   └──────── RandomStrategy
   │   │   │   └──────────── WeightedSumGreedyStrategy
   │   │   └──────────────── MinMinStrategy
   │   └──────────────────── CPOPStrategy
   └──────────────────────── HEFTStrategy

nn.Module ▷ GNNEncoder, _BiSAGELayer, TwoHeadPolicy
```

**Composition / aggregation (`◆`)**

| Whole | Part(s) |
|---|---|
| `TaskDAG` | `Task` (1..*), `networkx.DiGraph` |
| `Schedule` | `Assignment` (0..*) |
| `ComputeNode` | `speed_by_class: dict[TaskClass,float]` |
| `ClusterState` | `ComputeNode` (1..*), `TaskDAG` (1) |
| `ClusterEnv` | `Config` (1), `ClusterState` (0..1), `Schedule` (0..1) |
| `Observation` | `ComputeNode` (live list ref) |
| `TwoHeadPolicy` | `GNNEncoder` (1) → `_BiSAGELayer` (1..*) |
| `RLStrategy` | `TwoHeadPolicy` (1) |
| `PPOTrainer` | `TwoHeadPolicy` (1), `Config` (1), `Adam`, optional `SummaryWriter` |
| `RolloutBuffer` | `Transition` (0..*) → `ObsTensors` (1) |
| `TimingStrategy` | inner `BaseSchedulingStrategy` (1) |

**Dependency / uses (`- ->`)**

| Client | Depends on |
|---|---|
| `ClusterEnv` | `DAGFactory`, `make_cluster`, `placement`, `cost_model`, `build_observation`, `derive_rng/make_rng` |
| every strategy | `placement.earliest_start_finish` / `weighted_cost`, `cost_model`, `ranking` (HEFT/CPOP) |
| `run_episode` | `ClusterEnv`, `BaseSchedulingStrategy`, `SystemMonitor` |
| `PPOTrainer` | `ClusterEnv`, `RolloutBuffer`, `obs_to_tensors`, `run_episode`, `HEFTStrategy`, `RLStrategy` |
| `build_observation` | `ClusterState`, `cost_model.exec_time` |
| eval `run_grid` | `DAGFactory`, `make_cluster`, `ClusterEnv`, all strategies, `run_episode`, `compute_run_metrics` |
| `app/instance_viz` | `DAGFactory`, `make_cluster`, `ClusterEnv`, strategies, `run_episode`, `TimingStrategy`, `Config` |

---

## 6. Core Algorithms & Invariants

These are the behavioural rules a diagram or audit must preserve.

1. **`node_id == index`** — `ClusterEnv` and `TaskDAG` enforce that node/task ids are
   exactly their list index (validated on reset / construction).
2. **Append-only EFT (no insertion)** — `earliest_start_finish` places a task after
   `node.free_at_time` and after predecessor data arrives; never back-fills idle gaps.
   Honestly disclosed (vs insertion-based HEFT).
3. **Single objective evaluator** — `placement.weighted_cost` is the *only* place
   Δmakespan/Δenergy are computed; the env reward and WSG both call it ⇒ structural
   parity (the WSG control is exact, not approximate).
4. **Reward (telescoping, γ=1)** — per successful step:
   `r = −(w1·Δmk_norm + w2·Δen_norm)`; at the terminal step add `+w3·load_balance`.
   Δmakespan is the change in the **horizon** (max free time), so per-step rewards
   telescope to the total normalised makespan — exact return with `gamma=1`.
5. **Reveal-at-completion (noise)** — planning (reward, observation, cost) uses
   **nominal** durations; the actual noisy duration `exec·(1+ε)` is revealed only at
   commit. ε per task drawn from `derive_rng(seed, "noise|<sig>")`.
6. **Failure model** — each node has an exogenous failure time `t_f ~ Exp(1/rate)`
   from `derive_rng(seed, "failure|<sig>")`. If a placement's actual finish exceeds
   `t_f`, the node dies, the task is requeued, reward 0; `done=True` on deadlock
   (ready task but no alive node) or full completion.
7. **RNG isolation** — `make_rng(seed)` and `derive_rng(seed, salt)` give independent
   streams keyed by concern, so toggling noise never perturbs DAG/cluster generation.
8. **Reproducibility** — `cmd_train` seeds torch, numpy, and `random` from `--seed`.
9. **Fairness invariant** — every strategy (heuristic, greedy, RL) runs through the
   identical `ClusterEnv.step` via `run_episode`; the only difference is `predict`.
10. **Masking** — `TwoHeadPolicy` sets non-ready/non-alive logits to `−inf` ⇒ exactly
    zero probability; variable candidate-set sizes are handled per-instance (never a
    fixed `Discrete` space).
11. **GAE precondition** — `RolloutBuffer.compute_gae` requires complete episodes
    (last transition `done=True`).
12. **Load balance** = `1 − CV(busy time)` over alive nodes, clamped [0,1].
13. **Best-checkpoint selection** — training keeps the checkpoint with the best
    multi-criteria validation **objective**, not the last/lowest-makespan one.

---

## 7. Dynamic Behaviour / Control Flow (for sequence & activity diagrams)

### 7.1 Single decision-point step (`ClusterEnv.step`) — activity diagram

```
validate action (node in range, alive; task ready, unscheduled)
        │
        ▼
plan on NOMINAL cost:  weighted_cost(task,node,state)  → CostComponents
                       earliest_start_finish(...)      → (start, nominal_finish)
        │
        ▼
reveal actual: actual_exec = max(0, (nominal_finish-start)·(1+ε));  actual_finish = start+actual_exec
        │
        ▼
 actual_finish > t_f(node) ?
   ├─ yes → node.alive=False; task requeued; reward=0;
   │         done = (remaining>0 AND no node alive)   →  return (obs, 0, done, info)
   └─ no  → reward = −(w1·Δmk_norm + w2·Δen_norm)
            commit: node.free_at_time=actual_finish; record task_finish/task_node;
                    schedule.add(Assignment, actual_energy); scheduled.add(task)
            done = (len(scheduled)==n_tasks)
            if done: reward += w3·load_balance
            return (obs, reward, done, info)
```

### 7.2 Episode (`run_episode`) — sequence diagram

```
Caller → ClusterEnv: reset(dag, nodes) → (obs, info)
loop [until done]
    [SystemMonitor present] run_episode → SystemMonitor: check(state) → new_failures
    run_episode → ClusterEnv: state.dag.ready_set(scheduled) → ready
    run_episode → Strategy: predict(ready, state) → (task, node)
    run_episode → ClusterEnv: step((task,node)) → (obs, reward, done, info)
end
run_episode → Caller: (schedule, info)
```

### 7.3 PPO training (`cmd_train`) — sequence diagram

```
CLI.cmd_train(seed, config)
  ├ load_config → Config; seed torch/numpy/random
  ├ build TwoHeadPolicy(GNNEncoder); PPOTrainer(policy, cfg); ClusterEnv(cfg)
  ├ _build_val_instances(cfg) → fixed validation DAGs+clusters (disjoint seed stream)
  ├ _baselines(val, cfg) → HEFT/Random reference makespans & balances
  └ loop [done < total_updates] every eval_interval:
        PPOTrainer.train(env, k)
            └ loop k×: collect_rollouts → buffer.compute_gae → update
        _validate_rl(policy, val, baselines, cfg) → {mk/HEFT, en/HEFT, rl_balance, val_objective, …}
        append history row → write train_history_seed{seed}.csv (incremental)
        PPOTrainer.log_scalars(done, {...})            # optional TensorBoard
        if val_objective > best: save_checkpoint(models/rl_seed{seed}.pth)
  → PPOTrainer.close()
```

### 7.4 Evaluation grid (`cmd_eval` → `run_grid`) — activity diagram

```
load base Config + EvalConfig
build_dags         → held-out synthetic (pinned seeds × sizes) + every benchmark JSON
load_checkpoints   → one TwoHeadPolicy per models/rl_seed*.pth
build_strategies   → [heft, cpop, min_min, wsg, random] + one RLStrategy per checkpoint
for noise_std × beta × failures × instance × noise_seed × strategy:   # the regime grid
    make_cluster(derive_rng(...), n_nodes, beta)
    ClusterEnv(replace(cfg, seed=noise_seed, noise_std, failure_rate))
    run_episode(env, TimingStrategy(strategy), dag, nodes) → schedule, info
    compute_run_metrics(...) → row (+ completed flag)
summarize → eval_summary.csv ; compare_significance (paired Wilcoxon) → eval_significance.csv ; raw → eval_runs.csv
```

### 7.5 Dashboard run lifecycle (detached) — state machine

```
[idle] --click Train/Eval--> launch_detached(cmd, log) ; session_state["active_run"]={pid,...}
[running] --@st.fragment every 2s--> read pid_alive / count_history_rows / latest_metrics / tail_file
[running] --pid dies--> set run_finished ; rerun(scope=app) --> [finished] (static, no refresh)
[running] --click Stop--> killpg(SIGTERM) ; clear active_run --> [idle]
```

---

## 8. Actors & Use Cases (for use-case diagrams)

**Actors**

| Actor | Role |
|---|---|
| Researcher | Configures, trains, evaluates, inspects results (primary) |
| Dashboard User | Same person via the Streamlit UI |
| CI / Test runner | Executes pytest suite |
| TensorBoard (system) | External viewer for training curves |
| WfCommons dataset (system) | Source of real benchmark workflows |

**Use cases (UC)**

| UC | Actor | Entry point | Summary |
|---|---|---|---|
| UC1 Configure experiment | Researcher | Config tab / YAML | Edit/save weights, instance & PPO params |
| UC2 Train a policy | Researcher | `train` CLI / Run tab | PPO training for a seed; best-checkpoint saved + history CSV |
| UC3 Monitor training live | Dashboard User | Run tab fragment | Liveness, progress, latest metrics, log tail; Stop |
| UC4 Run evaluation grid | Researcher | `eval` CLI / Run tab | All strategies × regimes; summary/significance CSVs |
| UC5 Compare strategies | Dashboard User | Results tab | Mode filters, seed aggregation, abs/relative-to-HEFT, Pareto |
| UC6 Inspect a single instance | Dashboard User | "Граф та розклад" tab | Build DAG+cluster, schedule, view DAG graph + Gantt + metrics |
| UC7 View training curves | Researcher | TensorBoard button | Launch `tensorboard --logdir runs` |
| UC8 Generate benchmarks | Researcher | `tools/gen_wfcommons.py` | Produce WfFormat JSON instances |
| UC9 Statistical comparison | Researcher | eval significance | Paired Wilcoxon RL vs each baseline |

**Includes/extends:** UC2 «includes» validation-vs-HEFT; UC4 «includes» UC9; UC6
«extends» with a HEFT reference run; UC2/UC4 «extend» with UC7 (TensorBoard, gated).

---

## 9. Functional Decomposition — SADT / IDEF0

ICOM legend: **I** input (left), **C** control (top), **O** output (right),
**M** mechanism (bottom).

### A-0 (context) — "Schedule DAG workloads & evaluate RL vs heuristics"

- **I:** workload spec (synthetic params or WfCommons JSON), cluster spec.
- **C:** `config*.yaml` (weights w1/w2/w3, regime grid, PPO hyperparameters), random seed.
- **O:** trained policy checkpoints, schedules, metrics CSVs, comparison verdict.
- **M:** Python runtime, PyTorch, the `ClusterEnv` simulator, the dashboard.

### A0 — decomposition

```
A1 Generate instances        I: params/JSON      C: ccr,edge_prob,beta,seed   O: TaskDAG, ComputeNode[]   M: DAGFactory, cluster_factory
A2 Simulate scheduling        I: TaskDAG,nodes,   C: w1,w2,w3,noise_std,        O: Schedule, reward, info   M: ClusterEnv, placement,
   (one episode)                 strategy           failure_rate                                              cost_model, run_episode
A3 Decide assignment          I: ready,state      C: ranks/weights/policy      O: (task_id,node_id)         M: strategies / TwoHeadPolicy
A4 Train RL policy            I: env, val set     C: PPO hyperparams, seed     O: checkpoint, history CSV   M: PPOTrainer, RolloutBuffer, GAE
A5 Evaluate (regime grid)     I: checkpoints,     C: EvalConfig grid           O: summary/significance/runs M: run_grid, metrics, Wilcoxon
                                 baselines,DAGs                                   CSVs
A6 Present & visualise        I: CSVs, configs,   C: UI selections             O: tables, charts, DAG+Gantt M: Streamlit app + helpers
                                 checkpoints
```

### A2 — "Simulate scheduling" (further decomposition)

```
A21 Build observation     I: ClusterState,scheduled   C: normalization rules   O: Observation   M: observation.build_observation
A22 Evaluate cost         I: task,node,state          C: M_ref,E_ref           O: CostComponents M: placement.weighted_cost, cost_model
A23 Apply noise/failure   I: nominal finish           C: noise_std,failure_rate O: actual finish / death M: derive_rng, ClusterEnv.step
A24 Commit assignment     I: action,actual finish     C: —                     O: updated Schedule/state M: Schedule.add, ClusterState
A25 Compute reward        I: cost comps, balance      C: w1,w2,w3              O: scalar reward M: ClusterEnv.step
```

### A4 — "Train RL policy"

```
A41 Collect rollouts   I: env            C: rollout_episodes      O: RolloutBuffer   M: collect_rollouts, policy.act
A42 Compute advantages I: buffer         C: gamma=1, gae_lambda   O: advantages/returns M: RolloutBuffer.compute_gae
A43 PPO update         I: buffer         C: clip_eps,lr,epochs,entropy_coef O: losses M: PPOTrainer.update, Adam
A44 Validate vs HEFT   I: val instances  C: w1,w2,w3              O: mk/HEFT,en/HEFT,balance,objective M: _validate_rl, evaluate_vs_heft
A45 Persist            I: policy,history C: best objective        O: checkpoint, CSV, (TB) M: save_checkpoint, log_scalars
```

These ICOM tables translate directly into IDEF0 boxes with labelled arrows.

---

## 10. Dashboard (Presentation Layer) Architecture

`app/` is a presentation layer sitting on top of all layers. It interacts via four
channels: **(1)** read/write YAML configs, **(2)** run `drl_scheduler.py` via
`subprocess`, **(3)** read result CSVs, **(4)** call core/strategies/scheduler APIs
**read-only** (instance tab only). It never modifies core. Heavy imports
(Streamlit, Altair, matplotlib, torch) are deferred into render functions so the
pure helpers unit-test without them.

### Module map

| Module | Kind | Public surface |
|---|---|---|
| `io_utils.py` | pure | `find_column(columns, keywords, fallback)`, `load_csv(path)` (empty frame on error) |
| `run_manager.py` | pure/process | `pid_alive`, `_is_zombie`, `progress_fraction(rows, total_updates, eval_interval)`, `count_history_rows`, `latest_metrics`, `tail_file`, `read_run_params`, `launch_detached(cmd, log, cwd)`, `stop_run(pid)` |
| `analytics.py` | pure | `detect_mode_columns(df)`, `filter_by_mode(df, sel)`, `is_rl_strategy(name)`, `aggregate_rl_seeds(df)`, `relative_to_heft(df, value_cols)` |
| `instance_viz.py` | pure + core calls | `GanttSegment` ‹frozen dataclass›, `node_label`, `task_node_type_map`, `gantt_segments`, `instance_metrics`, `build_strategy`, `schedule_instance`, `STRATEGY_LABELS` |
| `streamlit_app.py` | UI + pure | config IO (`load_config`/`save_config`/`to_yaml`), `build_train_command`/`build_eval_command`, `discover_history_files`, `load_history`, tab/figure render fns, `main()` |

### The four tabs (UI in Ukrainian)

1. **⚙️ Конфігурація** — load/edit/save `config*.yaml` (typed widgets), live YAML
   preview, Save / Save As.
2. **▶️ Запуск** — detached train (seed picker) / eval; live `@st.fragment(run_every="2s")`
   status panel (liveness, progress bar, latest metrics, log tail, Stop); TensorBoard
   launcher.
3. **📊 Результати** — learning curves (`train_history_seed*.csv`), eval table with
   mode filters + RL-seed aggregation + absolute/relative-to-HEFT toggle, Pareto
   scatter (makespan vs energy, dashed HEFT=1 guides).
4. **🗂️ Граф та розклад** — pick DAG source (synthetic / benchmark), strategy
   (+ RL checkpoint), schedule one instance, render the **DAG graph** (networkx +
   matplotlib, nodes coloured by assigned node type, layered layout) and the **Gantt
   chart** (`broken_barh`, rows = nodes, bars coloured by task class), plus metrics
   with a HEFT reference.

### Detached-run record (`st.session_state["active_run"]`)
`{pid, kind, seed, log_path, history_csv, started_at, total_updates, eval_interval, cmd}`.

### Launch-context note
`streamlit run app/streamlit_app.py` puts only `app/` on `sys.path`; the module
prepends the project root so `from app import …` resolves.

---

## 11. Configuration Reference

`Config` (frozen dataclass, `src/utils/config.py`) — loaded from `config*.yaml`.

| Group | Fields |
|---|---|
| Reward weights | `w1` (makespan), `w2` (energy), `w3` (terminal balance) |
| Instance | `seed`, `n_tasks`, `n_nodes`, `n_layers`, `beta`, `ccr`, `edge_prob` |
| Stochasticity | `noise_std`, `failure_rate` |
| PPO | `lr`, `clip_eps`, `gae_lambda`, `ppo_epochs`, `minibatch_size`, `entropy_coef`, `entropy_coef_final`, `value_coef`, `rollout_episodes`, `total_updates`, `max_grad_norm` |
| Network | `gnn_hidden`, `gnn_layers` |
| Validation (TZ §9) | `eval_interval`, `n_val_dags`, `val_seed_base` |
| Optional | `tensorboard` (default `False`) |

`WfcommonsParams` (`wfcommons:` block): `default_mem`, `eps`, `bytes_to_unit`,
`mem_min`, `mem_max`, `memory_ref_bytes`.

`EvalConfig` (`eval:` block): `noise_std[]`, `beta[]`, `failure_rate`, `failures[]`,
`n_dags`, `dag_sizes[]`, `n_nodes`, `noise_seeds[]`, `dag_seed_base`, `benchmark_dir`,
`checkpoint_glob`, `results_dir`.

Two config files: **`config.yaml`** (small/dev defaults) and **`config.thesis.yaml`**
(full thesis grid: `n_dags=30`, 5 noise seeds, `failure_rate=0.002`).

---

## 12. Artifacts, File Layout & CLI

```
rl-scheduler/
├ drl_scheduler.py          # CLI: train / eval
├ config.yaml               # dev config
├ config.thesis.yaml        # full thesis grid
├ src/
│  ├ core/                  # Task, ComputeNode, TaskDAG, Schedule
│  ├ utils/                 # Config, seeding, normalization
│  ├ dag_factory/           # DAGFactory, synthetic, wfcommons_*
│  ├ env/                   # ClusterEnv, placement, cost_model, observation, cluster_factory
│  ├ strategies/            # base + heft/cpop/min_min/weighted_sum_greedy/random + ranking
│  ├ scheduler/             # run_episode, SystemMonitor
│  ├ rl/                    # gnn_encoder, policy, obs_tensors, rollout_buffer, ppo_trainer, rl_strategy
│  └ eval/                  # evaluate, metrics, significance, eval_config
├ app/                      # Streamlit dashboard (presentation)
├ tools/gen_wfcommons.py    # benchmark generator
├ dag_benchmarks/*.json     # WfCommons instances (blast/genome/montage)
├ models/rl_seed{0..4}.pth  # trained checkpoints
├ results/                  # train_history_seed*.csv, eval_runs.csv, eval_summary.csv, eval_significance.csv
├ runs/seed{seed}/          # TensorBoard event files (when enabled)
└ logs/                     # detached run logs
```

**CLI**
```
python drl_scheduler.py --config <cfg> train --seed <int>   # one model → models/rl_seed{seed}.pth + history CSV
python drl_scheduler.py --config <cfg> eval                 # regime grid → results/*.csv
streamlit run app/streamlit_app.py                          # dashboard
```

`drl_scheduler.py` helpers: `_build_val_instances(cfg)`, `_baselines(val, cfg)`,
`_validate_rl(policy, val, baselines, cfg)`, `cmd_train(seed, config)`,
`cmd_eval(config)`, `main(argv)`.

---

## 13. Testing Strategy

- **TDD throughout** (ruff + black clean, full type hints). pytest config:
  `testpaths=["tests"]`, marker `wfcommons` deselected by default.
- Core/env/strategies/rl/eval each have unit tests; the simulator's invariants
  (fairness, telescoping reward, EFT, masking, GAE precondition) are covered.
- App layer: `tests/test_streamlit_app.py` (pure helpers + launch-context),
  `tests/test_run_manager.py` (pid liveness w/ zombie reaping, progress, detached
  launch/stop — real subprocesses, no mocks), `tests/test_analytics.py`,
  `tests/test_instance_viz.py` (pure shaping + real-core HEFT integration),
  `tests/test_tensorboard_logging.py` (gated flag, no-op when off, graceful degrade).
- The Streamlit UI is exercised headlessly via `streamlit.testing.v1.AppTest`
  (renders all four tabs, drives the instance-build click) — rendering needs a
  runtime so it is not unit-tested, only smoke-verified.

---

## 14. Empirical Findings (context)

Final thesis grid (5 trained agents, 18 regimes, geometric means of the ratio to HEFT):
on synthetic graphs the RL agent uses 20.5 % less energy than HEFT (0.795) at a ~25 %
longer makespan (1.252); on the unseen WfCommons workflows it saves 8.5 % energy (0.915)
at 1.467× makespan. HEFT is energy-blind, so this is the intended trade-off. The agent
dominates CPOP on all three criteria on synthetic graphs. Against **WSG** (same-objective
greedy) it is close on synthetic graphs (0.795 vs 0.792 energy) and ahead on WfCommons
(energy 0.915 vs 0.960, balance 0.599 vs 0.512). Completion under failures matches the
baselines. These motivate the dashboard's absolute/relative-to-HEFT and per-regime
comparison views.
```
```

> Note: section §1 and §6 reference "TZ §…" markers that appear throughout the code
> docstrings — they point to the thesis technical specification (Технічне Завдання)
> sections and are preserved here for traceability.
