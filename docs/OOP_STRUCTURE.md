# SmartDAG Scheduler — Object-Oriented Structure & Design Patterns

> **Scope.** This report covers the object-oriented design of the repository:
> every class, what it is responsible for, how classes collaborate, which GoF
> design patterns appear (and where they don't), and how the objects cooperate at
> runtime during an episode, training, evaluation and in the dashboard.
>
> **Relation to `docs/ARCHITECTURE.md`.** That document is the field-level
> reference (exact signatures, config keys, IDEF0 decomposition). This one is the
> *design* view: why each class exists, which OOP principles it follows, and which
> patterns it plays a role in. Field tables are not repeated where
> `ARCHITECTURE.md` already has them.
>
> **Snapshot.** Written against the working tree on branch `main` (HEAD `64037ab`
> plus uncommitted `app/` and trainer changes), 2026-10-23. All `file:line`
> references point to that tree.

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Design Philosophy: a hybrid OO / functional codebase](#2-design-philosophy-a-hybrid-oo--functional-codebase)
3. [Class Inventory](#3-class-inventory)
4. [Overall Class Diagram](#4-overall-class-diagram)
5. [Detailed Class Reference](#5-detailed-class-reference)
   - 5.1 [Core domain — `src/core`](#51-core-domain--srccore)
   - 5.2 [Environment — `src/env`](#52-environment--srcenv)
   - 5.3 [Scheduling strategies — `src/strategies`](#53-scheduling-strategies--srcstrategies)
   - 5.4 [Scheduler loop & monitor — `src/scheduler`](#54-scheduler-loop--monitor--srcscheduler)
   - 5.5 [Reinforcement learning — `src/rl`](#55-reinforcement-learning--srcrl)
   - 5.6 [DAG creation — `src/dag_factory`](#56-dag-creation--srcdag_factory)
   - 5.7 [Evaluation — `src/eval`](#57-evaluation--srceval)
   - 5.8 [Configuration & utilities — `src/utils`](#58-configuration--utilities--srcutils)
   - 5.9 [Presentation — `app/` and the CLI](#59-presentation--app-and-the-cli)
6. [OOP Principles in Practice](#6-oop-principles-in-practice)
7. [GoF Design Patterns](#7-gof-design-patterns)
8. [Non-GoF Patterns & Idioms](#8-non-gof-patterns--idioms)
9. [How the System Works Together](#9-how-the-system-works-together)
10. [Object Lifetimes, Ownership & Mutation](#10-object-lifetimes-ownership--mutation)
11. [Design Assessment: Strengths, Issues & Recommendations](#11-design-assessment-strengths-issues--recommendations)
12. [Appendix A — Class Index](#appendix-a--class-index)
13. [Appendix B — Pattern-to-Code Map](#appendix-b--pattern-to-code-map)

---

## 1. Executive Summary

The system schedules a DAG of tasks onto a heterogeneous cluster (CPU/GPU/FPGA/TPU)
and compares a PPO-trained GraphSAGE policy against classical list-scheduling
heuristics. Its object model is **small and deliberately flat**: 32 classes, of which
only **one inheritance hierarchy is domain-defined** (`BaseSchedulingStrategy`, 7
concrete subclasses). Everything else is a value object, a data-transfer object, a
PyTorch module, or a single stateful service (`ClusterEnv`, `PPOTrainer`,
`RolloutBuffer`, `SystemMonitor`).

**The central design idea** is the **Strategy pattern used as a fairness
mechanism**: every scheduler — HEFT, CPOP, Min-Min, Weighted-Sum-Greedy, Random and
the RL policy — is a `BaseSchedulingStrategy` and is driven through the *same*
`run_episode` loop and the *same* `ClusterEnv.step`. The only thing that differs
between compared algorithms is one polymorphic call, `predict(ready, state)`. The
thesis comparison is fair because the architecture makes it so.

**GoF patterns present:**

| Pattern | Where | Fidelity |
|---|---|---|
| **Strategy** | `BaseSchedulingStrategy` + 7 subclasses; context = `run_episode` | Canonical, central |
| **Adapter** | `RLStrategy` (policy → strategy); `wfcommons_adapter` (WfFormat → `TaskDAG`); `obs_to_tensors` | Canonical (object adapter) + functional variants |
| **Decorator** | `TimingStrategy` wraps any strategy to time `predict` | Canonical |
| **Observer** | `SystemMonitor.subscribe/check` | Implemented, but **not wired** in production paths |
| **Factory** (Simple / parameterized) | `DAGFactory.create`, `make_cluster`, `build_strategies`, `instance_viz.build_strategy` | Simple Factory (not GoF Factory Method in the strict sense) |
| **Facade** | `ClusterEnv`; `TaskDAG` over networkx; `instance_viz.schedule_instance` | Canonical |
| **Prototype** | `dataclasses.replace(frozen_config, ...)` | Idiomatic Python form |
| **Composite** | `nn.Module` tree: `TwoHeadPolicy → GNNEncoder → ModuleList → _BiSAGELayer → SAGEConv` | Inherited from PyTorch |
| **Template Method** | `nn.Module.__call__` → overridden `forward()` | Inherited from PyTorch |

**Findings worth acting on** (details in [§11](#11-design-assessment-strengths-issues--recommendations)):

1. **Confirmed bug — stale rank cache.** `HEFTStrategy` and `CPOPStrategy` cache
   ranks keyed **only by `TaskDAG`**, but ranks also depend on the cluster.
   `run_grid` reuses one strategy instance across β values for the same DAG, so for
   β = 5 and β = 10 the baselines use ranks (and, for CPOP, the critical-path
   processor) computed for the β = 2 cluster. A reproduction on 10 held-out DAGs
   changed the HEFT result on 5/10 instances and CPOP on 8/10, with CPOP makespan
   off by as much as 2.2× (15.32 vs 6.90).
2. `SystemMonitor` (the Observer) is never passed to `run_episode` outside tests.
3. Strategy construction is duplicated in three places, and `DAGFactory` uses an
   `if/elif` chain; a registry would close both for modification.

---

## 2. Design Philosophy: a hybrid OO / functional codebase

The codebase is not "everything is a class". It mixes three styles, each used where
it fits best:

| Style | Used for | Examples |
|---|---|---|
| **Immutable value objects** (frozen dataclasses, enums) | Domain facts that never change after creation | `Task`, `Assignment`, `CostComponents`, `Config`, `EvalConfig`, `WfcommonsParams`, `GanttSegment`, `TaskClass`, `NodeType` |
| **Pure functions** (module-level) | Arithmetic and algorithms with no state | `cost_model.exec_time/energy/comm_time`, `placement.earliest_start_finish/weighted_cost`, `ranking.upward_rank/downward_rank`, `build_observation`, `generate_synthetic`, `parse_wfformat`, `metrics.*` |
| **Stateful objects** (classes with behaviour) | Things with identity and a lifecycle | `ClusterEnv`, `ComputeNode`, `Schedule`, `TaskDAG`, `RolloutBuffer`, `PPOTrainer`, `SystemMonitor`, strategy caches |
| **Polymorphic objects** | Interchangeable algorithms | `BaseSchedulingStrategy` hierarchy |

This is a **"functional core, imperative shell"** layout. The decision-critical
math (`placement.py`, `cost_model.py`, `ranking.py`) is side-effect-free and is
called from both the environment (to compute rewards) and the strategies (to make
decisions). Because the env reward and `WeightedSumGreedyStrategy` call the same
`weighted_cost` function, the two agree by construction. Mutation lives in a few
places: `ClusterEnv.step` (commits assignments), `ComputeNode` (free time,
alive flag), `Schedule.add`, and the training objects.

Why this matters for OOP analysis: several GoF roles are played by **functions or
modules** rather than classes (e.g. the WfCommons Adapter, the cluster Factory).
Python's first-class functions make a one-method class unnecessary, and the report
names the role in both cases.

---

## 3. Class Inventory

32 classes across 9 packages. "Kind" uses the stereotype the class actually has.

| # | Class | Module | Kind | Mutable? | Role (one line) |
|---|---|---|---|---|---|
| 1 | `TaskClass` | `src/core/task.py:7` | Enum | — | Workload category (data-parallel / sequential / streaming) |
| 2 | `Task` | `src/core/task.py:14` | frozen dataclass | No | One unit of work: cost, memory, class |
| 3 | `NodeType` | `src/core/compute_node.py:9` | Enum | — | Hardware kind (CPU/GPU/FPGA/TPU) |
| 4 | `ComputeNode` | `src/core/compute_node.py:17` | dataclass | **Yes** | A processor: speeds, power, bandwidth, runtime state |
| 5 | `TaskDAG` | `src/core/dag.py:10` | class | No (after init) | Validated, immutable task graph + precomputed levels |
| 6 | `Assignment` | `src/core/schedule.py:7` | frozen dataclass | No | One committed (task, node, start, finish) |
| 7 | `Schedule` | `src/core/schedule.py:15` | dataclass | **Yes** (append-only) | Episode result + metrics |
| 8 | `ClusterState` | `src/env/placement.py:12` | dataclass | **Yes** | Live simulation state shared with strategies |
| 9 | `CostComponents` | `src/env/placement.py:25` | frozen dataclass | No | Normalised Δmakespan, Δenergy of a candidate move |
| 10 | `Observation` | `src/env/observation.py:63` | dataclass | Arrays no / `nodes` live | Feature matrices + masks for the policy |
| 11 | `ClusterEnv` | `src/env/cluster_env.py:17` | class | **Yes** | The simulator (Gym-style `reset`/`step`) |
| 12 | `BaseSchedulingStrategy` | `src/strategies/base.py:8` | ABC | — | Strategy interface: `predict(ready, state)` |
| 13 | `HEFTStrategy` | `src/strategies/heft.py:15` | concrete strategy | cache | Upward-rank + EFT |
| 14 | `CPOPStrategy` | `src/strategies/cpop.py:33` | concrete strategy | cache | Critical path on one processor |
| 15 | `MinMinStrategy` | `src/strategies/min_min.py:7` | concrete strategy | No | Global min finish time |
| 16 | `WeightedSumGreedyStrategy` | `src/strategies/weighted_sum_greedy.py:12` | concrete strategy | No | Greedy on the RL objective (scientific control) |
| 17 | `RandomStrategy` | `src/strategies/random_strategy.py:9` | concrete strategy | RNG | Sanity-floor baseline |
| 18 | `SystemMonitor` | `src/scheduler/system_monitor.py:12` | class | **Yes** | Failure-event Observer subject |
| 19 | `_BiSAGELayer` | `src/rl/gnn_encoder.py:9` | `nn.Module` (private) | params | One bidirectional GraphSAGE layer |
| 20 | `GNNEncoder` | `src/rl/gnn_encoder.py:31` | `nn.Module` | params | Task/node embeddings + pooled context |
| 21 | `TwoHeadPolicy` | `src/rl/policy.py:20` | `nn.Module` | params | Actor (task head, node head) + critic |
| 22 | `ObsTensors` | `src/rl/obs_tensors.py:15` | dataclass | No (snapshot) | Torch view of an `Observation` |
| 23 | `Transition` | `src/rl/rollout_buffer.py:13` | dataclass | No | One (s, a, logπ, V, r, done) record |
| 24 | `RolloutBuffer` | `src/rl/rollout_buffer.py:23` | class | **Yes** | Trajectory storage + GAE |
| 25 | `PPOTrainer` | `src/rl/ppo_trainer.py:21` | class | **Yes** | PPO optimisation loop |
| 26 | `RLStrategy` | `src/rl/rl_strategy.py:13` | concrete strategy (adapter) | No | Policy exposed as a strategy |
| 27 | `DAGFactory` | `src/dag_factory/factory.py:13` | class (classmethods only) | — | Creates `TaskDAG` from a named source |
| 28 | `WfcommonsParams` | `src/dag_factory/wfcommons_config.py:9` | frozen dataclass | No | WfCommons mapping constants |
| 29 | `EvalConfig` | `src/eval/eval_config.py:9` | frozen dataclass | No | Evaluation-grid parameters |
| 30 | `TimingStrategy` | `src/eval/metrics.py:63` | concrete strategy (decorator) | timer | Measures `predict` wall-time |
| 31 | `Config` | `src/utils/config.py:9` | frozen dataclass | No | Training/env hyper-parameters |
| 32 | `GanttSegment` | `app/instance_viz.py:36` | frozen dataclass | No | One bar on the dashboard Gantt chart |

**By stereotype:** 2 enums · 13 dataclasses (7 frozen) · 1 ABC + 7 concrete
strategies · 3 `nn.Module`s · 6 plain service classes (`TaskDAG`, `ClusterEnv`,
`SystemMonitor`, `RolloutBuffer`, `PPOTrainer`, `DAGFactory`).

---

## 4. Overall Class Diagram

Mermaid (renders on GitHub / VS Code). Attributes are abbreviated; see §5 for detail.

```mermaid
classDiagram
    direction LR

    %% ---------- core ----------
    class TaskClass {
        <<enumeration>>
        DATA_PARALLEL
        SEQUENTIAL
        STREAMING
    }
    class NodeType {
        <<enumeration>>
        CPU
        GPU
        FPGA
        TPU
    }
    class Task {
        <<frozen>>
        +id int
        +base_cost float
        +mem_required float
        +task_class TaskClass
    }
    class ComputeNode {
        +node_id int
        +node_type NodeType
        +speed_by_class dict
        +power_w float
        +bandwidth float
        +free_at_time float
        +alive bool
        +speed(task_class) float
        +reset()
    }
    class TaskDAG {
        -_g DiGraph
        -_b_level dict
        -_t_level dict
        +n_tasks int
        +task(tid) Task
        +predecessors(tid) list
        +successors(tid) list
        +ready_set(scheduled) list
        +b_level(tid) float
        +critical_path_length() float
        +edge_index() list
    }
    class Assignment {
        <<frozen>>
        +task_id int
        +node_id int
        +start float
        +finish float
    }
    class Schedule {
        +assignments list
        +total_energy float
        +add(assignment, energy)
        +makespan() float
        +load_balance_index(alive_ids) float
    }

    %% ---------- env ----------
    class ClusterState {
        +nodes list
        +dag TaskDAG
        +task_finish dict
        +task_node dict
        +m_ref float
        +e_ref float
        +sim_time float
        +failure_times dict
        +noise_eps dict
    }
    class CostComponents {
        <<frozen>>
        +d_makespan_norm float
        +d_energy_norm float
    }
    class Observation {
        +task_features ndarray
        +node_features ndarray
        +globals ndarray
        +edge_index ndarray
        +ready_mask ndarray
        +alive_mask ndarray
        +nodes list
    }
    class ClusterEnv {
        +config Config
        +state ClusterState
        +schedule Schedule
        +scheduled set
        +reset(dag, nodes) tuple
        +step(action) tuple
    }

    %% ---------- strategies ----------
    class BaseSchedulingStrategy {
        <<abstract>>
        +predict(ready, state)* tuple
    }
    class HEFTStrategy {
        -_rank_cache WeakKeyDictionary
    }
    class CPOPStrategy {
        -_cache WeakKeyDictionary
    }
    class MinMinStrategy
    class WeightedSumGreedyStrategy {
        -_w1 float
        -_w2 float
    }
    class RandomStrategy {
        -_rng Generator
    }
    class RLStrategy {
        -_policy TwoHeadPolicy
    }
    class TimingStrategy {
        -_inner BaseSchedulingStrategy
        +predict_seconds float
    }

    BaseSchedulingStrategy <|-- HEFTStrategy
    BaseSchedulingStrategy <|-- CPOPStrategy
    BaseSchedulingStrategy <|-- MinMinStrategy
    BaseSchedulingStrategy <|-- WeightedSumGreedyStrategy
    BaseSchedulingStrategy <|-- RandomStrategy
    BaseSchedulingStrategy <|-- RLStrategy
    BaseSchedulingStrategy <|-- TimingStrategy
    TimingStrategy o-- BaseSchedulingStrategy : wraps

    %% ---------- scheduler ----------
    class SystemMonitor {
        -_subscribers list
        -_seen_dead set
        +subscribe(callback)
        +check(state) list
    }

    %% ---------- rl ----------
    class GNNEncoder {
        +forward(task_x, edge_index, node_x)
    }
    class BiSAGELayer {
        +fwd SAGEConv
        +rev SAGEConv
        +proj Linear
    }
    class TwoHeadPolicy {
        +encoder GNNEncoder
        +head_task Sequential
        +head_node Sequential
        +critic Sequential
        +act_from_tensors(t)
        +evaluate_tensors(t, task, node)
        +act_greedy(obs) tuple
    }
    class ObsTensors
    class Transition
    class RolloutBuffer {
        +transitions list
        +add(...)
        +compute_gae(gamma, lam)
    }
    class PPOTrainer {
        +policy TwoHeadPolicy
        +config Config
        +optimizer Adam
        +collect_rollouts(env, n)
        +update(buffer) dict
        +train(env, n_updates) list
    }

    %% ---------- factories / config ----------
    class DAGFactory {
        +create(source, rng, params)$ TaskDAG
        +load_from_wfcommons(path, rng, recipe)$ TaskDAG
    }
    class Config {
        <<frozen>>
    }
    class EvalConfig {
        <<frozen>>
    }
    class WfcommonsParams {
        <<frozen>>
    }

    %% ---------- relationships ----------
    Task --> TaskClass
    ComputeNode --> NodeType
    TaskDAG *-- "1..*" Task
    Schedule *-- "0..*" Assignment
    ClusterState o-- "1..*" ComputeNode
    ClusterState o-- "1" TaskDAG
    Observation o-- "1..*" ComputeNode : live ref
    ClusterEnv *-- ClusterState
    ClusterEnv *-- Schedule
    ClusterEnv --> Config
    ClusterEnv ..> DAGFactory : creates DAG
    ClusterEnv ..> Observation : builds
    ClusterEnv ..> CostComponents : uses
    BaseSchedulingStrategy ..> ClusterState : reads
    SystemMonitor ..> ClusterState : inspects
    RLStrategy o-- TwoHeadPolicy
    TwoHeadPolicy *-- GNNEncoder
    GNNEncoder *-- "1..*" BiSAGELayer
    RolloutBuffer *-- "0..*" Transition
    Transition *-- ObsTensors
    PPOTrainer o-- TwoHeadPolicy
    PPOTrainer --> Config
    PPOTrainer ..> RolloutBuffer : creates
    PPOTrainer ..> ClusterEnv : drives
    DAGFactory ..> TaskDAG : creates
    DAGFactory ..> WfcommonsParams
```

---

## 5. Detailed Class Reference

Each entry covers **responsibility**, **state**, **behaviour**, **collaborators**,
and **design notes** (invariants, encapsulation, pattern roles).

### 5.1 Core domain — `src/core`

The core package depends only on the standard library and networkx. It knows
nothing about simulation, learning or evaluation. Every other package depends on
it, and it depends on none of them.

#### `TaskClass` (Enum) and `NodeType` (Enum)

- **Responsibility:** closed vocabularies for workload kind and hardware kind.
- **Design notes:** Enums are used as **dictionary keys** throughout
  (`ComputeNode.speed_by_class: dict[TaskClass, float]`, `cost_model._AFFINITY`,
  `observation._TYPE_COL`). That gives a closed set, typo-proof lookups and stable
  `.value` strings for hashing (`ClusterEnv._instance_signature`). Adding a fifth
  node type means touching the affinity table, the TDP table, the type cycle and two
  observation column maps. This is acceptable for a fixed thesis model, but it is a
  hidden coupling to know about.

#### `Task` (frozen dataclass)

- **Responsibility:** the immutable description of one unit of work.
- **State:** `id`, `base_cost` (reference-machine time), `mem_required`, `task_class`.
- **Design notes:** a **Value Object**. Being frozen means a `Task` can be shared
  freely between the DAG, observations, strategies and metrics without defensive
  copies. Its `id` must equal its index in the DAG (enforced by `TaskDAG`, not by
  `Task` itself).

#### `ComputeNode` (mutable dataclass)

- **Responsibility:** a processor with static capabilities *and* dynamic runtime
  state.
- **State:** static: `node_id`, `node_type`, `speed_by_class`, `power_w`,
  `bandwidth`. Dynamic: `free_at_time` (when its queue empties) and `alive`.
- **Behaviour:** `speed(task_class)` looks up the speed for a task class;
  `reset()` returns the node to idle and alive.
- **Collaborators:** created by `make_cluster`; mutated **only** by
  `ClusterEnv.step` (sets `free_at_time`, sets `alive = False` on failure) and
  `ClusterEnv.reset` (calls `reset()`); read by everything else.
- **Design notes:** this class combines an *entity* (identity plus changing state)
  with a *specification* (speeds, power). That is why node lists can be **reused
  across episodes**: `reset()` restores the mutable half. The cost is aliasing: the
  same `ComputeNode` objects are referenced from `ClusterState.nodes`,
  `Observation.nodes` and the caller's list, so a mutation in `step` is visible
  everywhere (see [§10](#10-object-lifetimes-ownership--mutation)).

#### `TaskDAG`

- **Responsibility:** a validated, read-only task graph with precomputed
  structural metrics.
- **State (private):** `_g: nx.DiGraph` (node attribute `task`, edge attribute
  `data`), `_b_level`, `_t_level`.
- **Behaviour:** graph queries (`task`, `predecessors`, `successors`,
  `out_degree`, `out_data`, `edge_data`, `edge_index`); scheduling queries
  (`ready_set(scheduled)`); path metrics (`b_level`, `t_level`,
  `critical_path_length`, and a generic `longest_path_length(node_weight,
  edge_weight)` that takes **callables**).
- **Invariants enforced in the constructor:** task ids are exactly `0..N-1`, and the
  graph is acyclic. An invalid `TaskDAG` cannot exist.
- **Design notes:**
  - **Encapsulation / Facade.** networkx is fully hidden behind `_g`. Every method
    returns plain Python types (`list[int]`, `float`), so no caller imports
    networkx. The storage library could be replaced without touching any client.
  - **Deterministic ordering.** `predecessors`/`successors`/`ready_set` return
    *sorted* lists. Every strategy breaks ties by id, so the sort order is part of
    the reproducibility contract.
  - `longest_path_length` takes the weighting as **function arguments** (a
    lightweight Strategy). `ClusterEnv._compute_m_ref` uses it with
    "fastest exec, zero comm" weights.
  - Effectively **immutable after construction**: there are no mutators. That makes
    it safe as a `WeakKeyDictionary` key in strategy caches (identity-hashed).

#### `Assignment` (frozen dataclass)

- **Responsibility:** one committed placement `(task_id, node_id, start, finish)`.
- **Design notes:** a Value Object. `finish` is the **actual** (noisy) finish,
  because the env records the realised duration, not the plan.

#### `Schedule` (mutable dataclass)

- **Responsibility:** the result of an episode plus the metrics derived from it.
- **State:** `n_nodes`, `assignments: list[Assignment]`, `total_energy`.
- **Behaviour:** `add(assignment, energy)` (append-only), `makespan()`,
  `busy_time_by_node()`, `load_balance_index(alive_node_ids)` (= 1 − CV of busy
  time, clamped to [0, 1]).
- **Design notes:** an **append-only aggregate**: the only mutator adds. Metrics are
  computed on demand rather than cached, so they can never go stale. `n_nodes` is
  stored but never read; `load_balance_index` takes alive ids explicitly instead
  (dead nodes are excluded from balance).

---

### 5.2 Environment — `src/env`

The env package is the **simulator**. It has one stateful class (`ClusterEnv`),
three data classes, and four modules of functions.

#### `ClusterState` (mutable dataclass, `placement.py`)

- **Responsibility:** the single shared, live view of "the world right now".
- **State:** `nodes`, `dag`, `task_finish: dict[task→time]`,
  `task_node: dict[task→node]`, references `m_ref`/`e_ref`, `sim_time`, and the
  pre-drawn stochastic draws `failure_times` and `noise_eps`.
- **Design notes:**
  - This is the **Context object** handed to every strategy's `predict`. The
    Strategy pattern needs a context the strategies can read, and this is it.
  - It is a **passive data holder**. All behaviour that interprets it lives in pure
    functions (`earliest_start_finish`, `weighted_cost`, `horizon`). That is a
    deliberate trade-off: an anemic class, but stateless, unit-testable math.
  - The stochastic draws (`noise_eps`, `failure_times`) are **pre-sampled at reset**
    and stored in the state. They are therefore part of the instance, and every
    strategy sees exactly the same noise and failures. This is what makes paired
    comparisons valid.
  - Encapsulation is **by convention only**: strategies receive the mutable object
    and could in principle write to it. No strategy does, but the type system does
    not prevent it (a read-only `Protocol` view would).

#### `CostComponents` (frozen dataclass)

- Normalised `(Δmakespan / M_ref, Δenergy / E_ref)` for a *hypothetical* placement.
  It is the return type of `weighted_cost`, the **single objective evaluator** shared
  by the env reward and `WeightedSumGreedyStrategy`.

#### `Observation` (dataclass)

- **Responsibility:** the policy-facing encoding of a `ClusterState`: a `(N × 15)`
  task-feature matrix, a `(M × 9)` node-feature matrix, 2 globals, the edge index, and
  `ready_mask`/`alive_mask`.
- **Design notes:** a **DTO** produced by the function `build_observation`.
  Column indices are module constants (`T_BASE_COST … T_OUTDATA`, `N_TYPE_CPU …
  N_ALIVE`), so the feature layout is defined in one place. The `nodes` field is a
  **live reference** to the env's node list. This aliasing is documented, and it is
  why `RolloutBuffer` stores `ObsTensors` snapshots rather than `Observation`s.

#### `ClusterEnv`

- **Responsibility:** the discrete-event simulator. It owns the episode lifecycle and
  is the **only** writer of simulation state.
- **State:** `config`, private `_rng`, `state: ClusterState | None`,
  `schedule: Schedule | None`, `scheduled: set[int]`.
- **Behaviour:**
  - `reset(dag=None, nodes=None) → (Observation, info)`. Uses the given instance or
    samples one (via `DAGFactory` and `make_cluster`). Validates `node_id == index`,
    resets nodes, computes the lower bounds `M_ref`/`E_ref`, hashes the instance
    (`_instance_signature`, crc32) to derive noise/failure RNG streams, and builds
    the initial `ClusterState`, `Schedule` and `Observation`.
  - `step((task_id, node_id)) → (obs, reward, done, info)`. Validates the action,
    plans on **nominal** costs, reveals the **actual** noisy duration, applies the
    failure rule, commits on success, computes the telescoping reward plus the
    terminal balance bonus, and builds the next observation.
  - Static helpers `_instance_signature`, `_compute_m_ref`, `_compute_e_ref`. These
    are **pure class-level functions** with no access to `self`, which is the right
    choice.
- **Design notes:**
  - Implements the **Gymnasium protocol by convention** (`reset`/`step` with the
    classic 4-tuple). It does not subclass `gym.Env`, which avoids the dependency.
    It is structurally typed (duck-typed) against the Gym interface.
  - **Facade** over `cost_model`, `placement`, `observation`, `cluster_factory`,
    `DAGFactory` and `seeding`. Clients (`run_episode`, `PPOTrainer`) only call
    `reset`/`step`.
  - **Defensive programming**: `step` rejects dead nodes, already-scheduled tasks,
    non-ready tasks and out-of-range ids. A buggy strategy fails loudly instead of
    silently corrupting the comparison.
  - **Instance-keyed randomness**: noise and failures depend on `(seed, instance
    signature)`, not on how many episodes ran before. Re-running the same instance
    with the same seed gives identical noise, whichever strategy runs and in
    whatever order.

#### Functional modules (not classes, but part of the object model)

| Module | Public functions | Role |
|---|---|---|
| `cost_model.py` | `exec_time`, `energy`, `comm_time`, `make_speed_table` | Stateless physics of the cluster model |
| `placement.py` | `horizon`, `earliest_start_finish`, `weighted_cost` | The objective evaluator (append-only EFT) |
| `observation.py` | `build_observation` | `ClusterState` → `Observation` |
| `cluster_factory.py` | `make_cluster(rng, n_nodes, beta)` | **Factory function** for heterogeneous clusters (round-robin types, TDP ranges, β-scaled speed table) |

---

### 5.3 Scheduling strategies — `src/strategies`

#### `BaseSchedulingStrategy` (ABC)

```python
class BaseSchedulingStrategy(ABC):
    @abstractmethod
    def predict(self, ready: list[int], state: ClusterState) -> tuple[int, int]: ...
```

- **Responsibility:** the **Strategy interface**: given the ready tasks and the live
  state, choose one `(task_id, node_id)`.
- **Contract (from the docstring):** the returned task must be in `ready`, and the
  node must be the index of an **alive** node. `ClusterEnv.step` enforces this.
- **Design notes:** a narrow interface (one method) and a pure *query*: strategies
  never mutate state, they only propose. That separation (the strategy decides, the
  env commits) is what lets one loop drive every algorithm fairly.

#### Concrete strategies

| Class | Own state | Task choice | Node choice | Shared helpers used |
|---|---|---|---|---|
| `HEFTStrategy` | `_rank_cache: WeakKeyDictionary[TaskDAG, ranks]` | max upward rank (tie: lowest id) | alive node with min EFT | `ranking.upward_rank`, `placement.earliest_start_finish` |
| `CPOPStrategy` | `_cache: WeakKeyDictionary[TaskDAG, (priority, cp_set, cp_proc)]` | max (up + down rank) | critical-path task → CP processor if alive; else min EFT | `ranking.*`, `critical_path_set`, `critical_path_processor` |
| `MinMinStrategy` | — | joint argmin of finish time over (ready × alive) | (same) | `earliest_start_finish` |
| `WeightedSumGreedyStrategy` | `_w1`, `_w2` | joint argmin of `w1·Δmk + w2·Δen` | (same) | `placement.weighted_cost` (same function as the env reward) |
| `RandomStrategy` | `_rng` (injected) | uniform over ready | uniform over alive | — |
| `RLStrategy` (in `src/rl`) | `_policy` | `policy.act_greedy(obs)` task head | node head | `build_observation`, `horizon` |
| `TimingStrategy` (in `src/eval`) | `_inner`, `predict_seconds` | delegates | delegates | `time.perf_counter` |

**Design notes:**

- **Polymorphism through one method.** No strategy overrides anything else, and no
  strategy is subclassed further. The hierarchy is one level deep, which avoids the
  usual problems of deep inheritance.
- **Shared logic lives in functions, not a base class.** EFT, ranks and weighted
  cost are module functions in `placement.py`/`ranking.py`, not protected methods on
  `BaseSchedulingStrategy`. This is composition over inheritance: `RLStrategy` and
  `TimingStrategy` inherit none of the heuristic helpers they don't need.
- **Failure handling is uniform and reactive.** Every strategy filters `alive`
  nodes itself, and CPOP falls back to EFT when its critical-path processor dies. No
  strategy gets advance knowledge of failures.
- **Memoisation via `WeakKeyDictionary`.** HEFT/CPOP compute ranks once per DAG
  object, and entries disappear when the DAG is garbage-collected (no memory leak
  across thousands of training episodes). **However, the cache key is incomplete**:
  ranks depend on the node list too. See [§11.2](#112-issues-found) for the
  confirmed bug.
- `RandomStrategy` takes its RNG by **constructor injection** rather than using
  global numpy state. This is consistent with the project-wide rule of no global
  randomness.

#### `ranking.py` (functions)

`upward_rank` / `downward_rank` are memoised recursive DFS functions over the DAG
using **cluster-averaged** execution and communication costs. They are the canonical
Topcuoglu definitions and are kept separate from `TaskDAG.b_level`/`t_level`, which
are structural, `base_cost`-weighted, and used only as observation features.

---

### 5.4 Scheduler loop & monitor — `src/scheduler`

#### `run_episode(env, strategy, dag=None, nodes=None, monitor=None)` (function)

```python
env.reset(dag=dag, nodes=nodes)
while not done:
    if monitor is not None: monitor.check(env.state)
    if not any(n.alive for n in env.state.nodes): break          # deadlock
    ready  = env.state.dag.ready_set(env.scheduled)
    action = strategy.predict(ready, env.state)                   # ← the only varying call
    _, _, done, info = env.step(action)
return env.schedule, info
```

- **Role:** the **Context** of the Strategy pattern, and the **fairness
  invariant** in code. Training validation, the evaluation grid, and the dashboard
  all call it.
- **Design notes:** it is a free function rather than a `TaskScheduler` class
  (the module is still named `task_scheduler.py`). It holds no state between
  episodes, so a function is the right granularity.

#### `SystemMonitor`

- **Responsibility:** the **Observer subject** for node-failure events.
- **State:** `_subscribers: list[Callable[[ClusterState], None]]`,
  `_seen_dead: set[int]`.
- **Behaviour:** `subscribe(callback)`; `check(state)` diffs the current dead set
  against the last seen one, notifies every subscriber once per newly dead node, and
  returns the new failures.
- **Design notes:** uses **callables as observers** (Pythonic: no `Observer`
  interface class is needed). It is a **pull-then-push** design: the loop polls
  `check` at each decision point, and the monitor pushes to subscribers. See
  [§7.4](#74-observer--systemmonitor) for the fact that production code never wires
  it in.

---

### 5.5 Reinforcement learning — `src/rl`

#### `_BiSAGELayer(nn.Module)` (module-private)

- One message-passing layer with **two** `SAGEConv` streams: forward edges (messages
  from predecessors) and reversed edges (messages from successors), concatenated
  and projected. Each task embedding sees both upstream and downstream context.
- The leading underscore marks it as an implementation detail of `GNNEncoder`, so
  encapsulation works at module level too.

#### `GNNEncoder(nn.Module)`

- **Responsibility:** turn feature matrices into embeddings.
- **Structure:** `input_proj` (Linear 15→H) → `layers: ModuleList[_BiSAGELayer] × L`
  → per-task `h`; graph context `g = mean(h)`; `node_mlp` (9→H→H) → per-node `n_emb`;
  cluster context `c = mean(n_emb)`.
- **Returns** `(h, g, n_emb, c)`. The policy builds its heads on top of this.

#### `TwoHeadPolicy(nn.Module)`

- **Responsibility:** the actor-critic. It factorises the joint action
  autoregressively: `π(task, node | s) = π(task | s) · π(node | s, task)`.
- **Composition:** owns a `GNNEncoder` (**injected through the constructor**), plus
  `head_task`, `head_node` and `critic` MLPs.
- **Behaviour, layered from primitives to entry points:**

  | Level | Methods | Purpose |
  |---|---|---|
  | Primitives | `encode`, `task_logits`, `node_logits`, `value` | Building blocks; masking sets non-candidates to `−inf` |
  | Tensor API | `act_from_tensors`, `evaluate_tensors` | Used by `PPOTrainer` (sampling / re-evaluation for the PPO ratio) |
  | Observation API | `act`, `evaluate_action`, `act_greedy` | Convenience wrappers that call `obs_to_tensors` first; `act_greedy` (argmax) is used by `RLStrategy` |

- **Design notes:**
  - **Pointer-style scoring** replaces a fixed `Discrete(N·M)` action space: each
    candidate is scored independently, so the same network handles any number of
    tasks or nodes.
  - **Dependency injection** of the encoder allows tests to substitute a small one.
    `TwoHeadPolicy` doesn't know how the encoder is configured.
  - The tensor API and the observation API are kept separate, so training never pays
    the conversion cost twice (the buffer already stores `ObsTensors`).

#### `ObsTensors` (dataclass) + `obs_to_tensors` (function)

- A typed torch mirror of `Observation` **without** the live `nodes` reference. It
  is the immutable snapshot that makes stored transitions safe. `obs_to_tensors` is
  a small **Adapter** from numpy to torch.

#### `Transition` (dataclass) and `RolloutBuffer`

- `Transition`: one step `(obs, task_id, node_id, log_prob, value, reward, done)`.
- `RolloutBuffer`: `add`, `__len__`, `compute_gae(gamma, lam)`, `clear`.
  - Implements the **sized protocol** (`__len__`), so `len(buffer)` works.
  - Its state is **temporally coupled**: `advantages`/`returns` are `None` until
    `compute_gae` runs. `PPOTrainer.update` checks this and raises a clear error,
    and `compute_gae` refuses a trailing incomplete episode. Both preconditions are
    explicit and enforced.

#### `PPOTrainer`

- **Responsibility:** from-scratch PPO (clipped surrogate, value loss, entropy
  bonus with linear annealing, gradient clipping, γ fixed at 1.0 so the telescoping
  reward sums exactly).
- **State:** `policy` (shared reference), `config`, `optimizer: Adam`,
  `_global_update` (persists across chunked `train()` calls for annealing), and a
  **lazily created** optional TensorBoard writer `_tb`.
- **Behaviour:** `collect_rollouts` → `update` → `train` (the loop); plus
  `current_entropy_coef`, `log_scalars`, `close`, `evaluate_vs_heft`,
  `save_checkpoint`, `load_checkpoint`.
- **Design notes:**
  - **Aggregation, not ownership, of the policy.** The caller creates the policy and
    passes it in. Because `cmd_train` keeps a reference, it can validate the same
    policy object between training chunks.
  - **Lazy initialisation / soft dependency.** The `SummaryWriter` is imported and
    created on first use, and only if `config.tensorboard` is set. If `tensorboard`
    is missing, logging silently disables itself, so training works without the
    package.
  - **Several responsibilities in one class**: optimisation, rollout collection,
    HEFT benchmarking, checkpoint I/O and logging. This is the clearest SRP tension in
    the codebase ([§11](#11-design-assessment-strengths-issues--recommendations)).
    `evaluate_vs_heft` is effectively superseded by `drl_scheduler._validate_rl`.

#### `RLStrategy(BaseSchedulingStrategy)`

```python
def predict(self, ready, state):
    scheduled = set(state.task_finish.keys())
    obs = build_observation(state, scheduled, current_makespan=horizon(state.nodes))
    return self._policy.act_greedy(obs)
```

- **Role:** an **object Adapter**. The *adaptee* `TwoHeadPolicy` speaks
  `Observation → (task, node)`, the *target* interface speaks
  `(ready, ClusterState) → (task, node)`. The adapter rebuilds the observation from
  the state and uses greedy action selection.
- **Note:** it ignores the `ready` argument and re-derives readiness from
  `state.task_finish`. That is equivalent today, because the env's `scheduled` set
  and `task_finish` keys always match, but it is an implicit coupling.

---

### 5.6 DAG creation — `src/dag_factory`

#### `DAGFactory`

```python
class DAGFactory:
    @classmethod
    def create(cls, source: str, rng, **params) -> TaskDAG:
        if source == "synthetic":  return generate_synthetic(rng, ...)
        if source == "wfcommons":  return cls.load_from_wfcommons(...)
        raise ValueError(f"Unknown DAG source: {source!r}")

    @classmethod
    def load_from_wfcommons(cls, path, rng, recipe=None, config_path="config.yaml") -> TaskDAG: ...
```

- **Role:** a **Simple (parameterized) Factory**: a string key selects the
  product-creation routine, and every product has the same type (`TaskDAG`). It has
  no instances; it is a namespace of classmethods.
- **Products:** `generate_synthetic` (layered random DAG: acyclic by construction,
  log-normal costs, CCR-scaled edge volumes) and `parse_wfformat` (real scientific
  workflows).

#### `WfcommonsParams` (frozen dataclass) + `load_wfcommons_params`

- Typed, frozen mapping constants for the WfCommons conversion.

#### `wfcommons_adapter.parse_wfformat` and `wfcommons_classes` (functions)

- A **functional Adapter** from the external WfFormat v1.5 JSON schema to the
  internal `TaskDAG` model. The mapping is explicit: `runtimeInSeconds → base_cost`,
  task name → `TaskClass` (curated per-recipe table with a deterministic MD5 hash
  fallback), memory rescaling, and edge volumes from shared files. The module is
  pure: no I/O and no `import wfcommons`, so it is testable with in-memory dicts.

---

### 5.7 Evaluation — `src/eval`

#### `EvalConfig` (frozen dataclass)

- Grid axes (`noise_std`, `beta`, `failures`), dataset sizes, seeds and paths.

#### `TimingStrategy(BaseSchedulingStrategy)`

```python
def predict(self, ready, state):
    t0 = time.perf_counter()
    action = self._inner.predict(ready, state)
    self.predict_seconds += time.perf_counter() - t0
    return action
```

- **Role:** a textbook **Decorator**. It has the same interface as the component,
  holds a reference to the wrapped component, delegates to it, and adds behaviour
  (timing). It wraps *any* strategy, including `RLStrategy`.

#### Functions

- `metrics.py`: `utilisation`, `slr`, `speedup`, `compute_run_metrics`. Pure
  functions of a finished `Schedule`.
- `evaluate.py`: `build_dags`, `load_checkpoints`, `build_strategies` (a **Simple
  Factory** of the strategy set), `run_grid`, `summarize`, `compare_significance`,
  `write_results`, `print_tables`.
- `significance.py`: `paired_wilcoxon`.

---

### 5.8 Configuration & utilities — `src/utils`

#### `Config` (frozen dataclass) + `load_config`

- 29 typed fields. Optional keys have defaults, which keeps old YAML files valid.
- **Immutability + `dataclasses.replace`** is how variations are produced:
  `cmd_train` overrides `seed`, `_baselines` makes a "clean" copy (no noise, no
  failures), and `run_grid` makes one copy per regime. The original is never
  mutated. This is the Prototype pattern in its idiomatic Python form ([§7.6](#76-prototype--dataclassesreplace-on-frozen-configs)).

#### `seeding.make_rng` / `seeding.derive_rng`

- **No global RNG state, ever.** `derive_rng(seed, salt)` derives an independent
  stream per concern (`"noise|<sig>"`, `"failure|<sig>"`, `"val-cluster"`,
  `"cluster-beta5.0"`). This is the reason the codebase has no Singleton: the usual
  "global RNG singleton" was deliberately replaced by explicit, injectable streams.

`normalization.safe_div` exists and is tested but has no production caller.

---

### 5.9 Presentation — `app/` and the CLI

#### `GanttSegment` (frozen dataclass, `app/instance_viz.py`)

- A view-model for one Gantt bar. It is produced by `gantt_segments(schedule, dag,
  nodes)`, which is pure and has no matplotlib dependency, so it is unit-testable.

#### `app/` module roles

| Module | Role | Pattern notes |
|---|---|---|
| `instance_viz.py` | Build one instance + schedule it for the DAG/Gantt tab | `build_strategy(name, ...)` = **Simple Factory**; `schedule_instance(...)` = **Facade** over `ClusterEnv` + `TimingStrategy` + `run_episode` |
| `run_manager.py` | Detached-process lifecycle (`launch_detached`, `pid_alive`, `stop_run`, progress from CSV) | Integration with the core happens **across a process boundary** (CLI subprocess) |
| `analytics.py` | Pure pandas shaping of result CSVs | — |
| `io_utils.py` | Schema-tolerant CSV helpers (`find_column`, `load_csv`) | — |
| `streamlit_app.py` | Four tabs (config, run, results, instance) | Streamlit imports deferred into functions so the module is importable in tests |

#### `drl_scheduler.py` (CLI)

- The **composition root**: the one place where concrete classes are chosen and
  wired together (`GNNEncoder` → `TwoHeadPolicy` → `PPOTrainer`, `ClusterEnv`,
  `HEFTStrategy`, `RandomStrategy`, `RLStrategy`). It contains no classes itself:
  `cmd_train`, `cmd_eval`, `_validate_rl`, `_baselines`, `_build_val_instances`,
  `main`.

---

## 6. OOP Principles in Practice

### 6.1 Encapsulation

| Mechanism | Examples |
|---|---|
| Private attributes (`_` prefix) | `TaskDAG._g/_b_level/_t_level`, `ClusterEnv._rng`, strategy `_cache`/`_rng`/`_w1`, `PPOTrainer._tb/_global_update`, `SystemMonitor._subscribers/_seen_dead` |
| Module-private classes/constants | `_BiSAGELayer`, `_AFFINITY`, `_TDP_RANGE`, `_TYPE_COL`, `_CP_TOL` |
| Validated construction | `TaskDAG.__init__` (ids, acyclicity), `ClusterEnv.reset` (`node_id == index`, non-degenerate refs) |
| Guarded mutation | `ClusterEnv.step` is the only commit path and validates every action |
| Immutability | 7 frozen dataclasses + 2 enums |

**Weak spot:** `ClusterState` and `ComputeNode` are public mutable dataclasses passed
by reference to strategies. Read-only access depends on discipline, not on types.

### 6.2 Abstraction

The main abstraction boundary is `BaseSchedulingStrategy.predict`. The scheduler
loop, evaluation grid and dashboard depend only on it and never on HEFT, CPOP or RL
specifically. A second, implicit abstraction is the Gym-style `reset`/`step`
protocol of `ClusterEnv`.

### 6.3 Inheritance

Inheritance is **minimal and shallow**:

- `BaseSchedulingStrategy` → 7 subclasses (depth 1). This is interface inheritance
  only: the base has no concrete methods to inherit.
- `nn.Module` → `GNNEncoder`, `_BiSAGELayer`, `TwoHeadPolicy`. Framework
  inheritance, required by PyTorch.
- `Enum` → `TaskClass`, `NodeType`.

No class extends another domain class. Behaviour is reused through **functions and
composition** instead.

### 6.4 Polymorphism

- **Subtype polymorphism:** `strategy.predict(...)` in `run_episode`. Seven
  implementations, one call site per loop.
- **Duck typing / structural:** `ClusterEnv` satisfies the Gym protocol without
  inheriting; `SystemMonitor` accepts any `Callable[[ClusterState], None]`.
- **Higher-order functions:** `TaskDAG.longest_path_length(node_weight,
  edge_weight)`.

### 6.5 Composition over inheritance

| Whole | Part | How obtained |
|---|---|---|
| `TwoHeadPolicy` | `GNNEncoder` | constructor injection |
| `PPOTrainer` | `TwoHeadPolicy`, `Config` | constructor injection |
| `RLStrategy` | `TwoHeadPolicy` | constructor injection |
| `TimingStrategy` | any `BaseSchedulingStrategy` | constructor injection |
| `RandomStrategy` | `np.random.Generator` | constructor injection |
| `WeightedSumGreedyStrategy` | `w1`, `w2` | constructor injection |
| `ClusterEnv` | `ClusterState`, `Schedule` | created in `reset` |
| `RolloutBuffer` | `Transition`s | created in `add` |

Every collaborator that varies is **injected** (constructor injection without a DI
framework), which is why the test suite can build each class in isolation.

### 6.6 SOLID scorecard

| Principle | Assessment |
|---|---|
| **S** — Single Responsibility | Mostly good: `TaskDAG` (graph), `Schedule` (result), `ClusterEnv` (simulation), and each strategy (one algorithm). **Exception:** `PPOTrainer` (optimisation + rollouts + HEFT eval + checkpoint I/O + logging). |
| **O** — Open/Closed | Adding a **strategy** requires no change to `run_episode`, `ClusterEnv` or metrics (good). Adding a **DAG source** requires editing `DAGFactory.create` (`if/elif`), and a new strategy must be registered by hand in three construction sites (`build_strategies`, `instance_viz.build_strategy`, `STRATEGY_LABELS`). |
| **L** — Liskov Substitution | All 7 strategies are freely substitutable, as `run_grid` and `TimingStrategy` demonstrate. Minor caveat: `RLStrategy` ignores the `ready` argument (works because the derived set is equivalent). |
| **I** — Interface Segregation | Excellent: the strategy interface is one method. |
| **D** — Dependency Inversion | High-level `run_episode` depends on the abstraction `BaseSchedulingStrategy`. However, strategies depend on the *concrete* `ClusterState` dataclass rather than a read-only protocol, and `ClusterEnv` directly imports `DAGFactory`/`make_cluster` for its "sample an instance" default. |

---

## 7. GoF Design Patterns

Each pattern section gives: **intent**, **participants mapped to code**, **how it
appears**, **why here**, and **deviations** from the canonical form.

### 7.1 Strategy — *the* central pattern ✅ canonical

**Intent (GoF):** define a family of algorithms, encapsulate each one, and make them
interchangeable; the algorithm varies independently of the clients that use it.

| GoF participant | Code |
|---|---|
| Strategy | `BaseSchedulingStrategy` (`src/strategies/base.py:8`) |
| ConcreteStrategy | `HEFTStrategy`, `CPOPStrategy`, `MinMinStrategy`, `WeightedSumGreedyStrategy`, `RandomStrategy`, `RLStrategy`, `TimingStrategy` |
| Context | `run_episode` (`src/scheduler/task_scheduler.py:11`) together with `ClusterEnv` |
| Data passed to the strategy | `ready: list[int]`, `state: ClusterState` |

```mermaid
classDiagram
    class run_episode {
        <<context>>
    }
    class BaseSchedulingStrategy {
        <<interface>>
        +predict(ready, state) tuple
    }
    run_episode --> BaseSchedulingStrategy : predict()
    BaseSchedulingStrategy <|.. HEFTStrategy
    BaseSchedulingStrategy <|.. CPOPStrategy
    BaseSchedulingStrategy <|.. MinMinStrategy
    BaseSchedulingStrategy <|.. WeightedSumGreedyStrategy
    BaseSchedulingStrategy <|.. RandomStrategy
    BaseSchedulingStrategy <|.. RLStrategy
```

**Why here:** this pattern carries the thesis methodology. Because every algorithm
is a strategy behind one interface, they all go through the same simulator code:
same validation, same noise, same failure rule, same metrics. Without it, each
baseline would need its own episode loop, and fairness would depend on keeping
several loops in sync by hand.

**Deviations:** the context is a function, not an object, and the strategy receives
the full mutable `ClusterState` instead of a narrowed read-only view.

**Secondary, lightweight Strategy uses:** `TaskDAG.longest_path_length` takes its
node/edge weighting as callables. `SystemMonitor` subscribers are callables.

### 7.2 Adapter ✅ canonical (object adapter) + functional variants

**Intent:** convert the interface of a class into another interface clients expect.

**(a) `RLStrategy` — object adapter**

| GoF participant | Code |
|---|---|
| Target | `BaseSchedulingStrategy.predict(ready, state)` |
| Adaptee | `TwoHeadPolicy.act_greedy(obs: Observation)` |
| Adapter | `RLStrategy` (`src/rl/rl_strategy.py:13`) |

The adapter translates `ClusterState → Observation` (via `build_observation` and
`horizon`) and forwards the call. This is what lets a neural network appear in the
evaluation table next to HEFT with **zero** special-casing in `run_episode`,
`run_grid`, `_validate_rl` or the dashboard.

**(b) `wfcommons_adapter.parse_wfformat` — functional adapter**

External schema (WfFormat JSON: string ids, `parents`/`children`, files, runtimes)
→ internal `TaskDAG` (contiguous int ids in topological order, typed `Task`s,
volume-weighted edges). The module docstring says so: *"Pure WfFormat v1.5 →
TaskDAG parser."*

**(c) `obs_to_tensors` — data adapter** (numpy `Observation` → torch `ObsTensors`).

**(d) `TaskDAG` over `networkx.DiGraph`.** This sits between Adapter and Facade: it
re-expresses networkx's general graph API as a domain-specific interface
(`ready_set`, `b_level`, `edge_data`).

### 7.3 Decorator ✅ canonical

**Intent:** attach additional responsibilities to an object dynamically, keeping
the same interface.

| GoF participant | Code |
|---|---|
| Component | `BaseSchedulingStrategy` |
| ConcreteComponent | any strategy |
| Decorator | `TimingStrategy` (`src/eval/metrics.py:63`), which **is-a** and **has-a** `BaseSchedulingStrategy` |

```python
timed = TimingStrategy(strategy)                      # wrap
schedule, info = run_episode(env, timed, dag=dag, nodes=nodes)
overhead_ms = timed.predict_seconds * 1000            # read the added state
```

**Why here:** measuring decision overhead (a thesis metric) must not change any
algorithm, and must apply equally to all of them. Because the Decorator conforms to
the strategy interface, `run_episode` is unaware of it. It is used in
`run_grid` and `instance_viz.schedule_instance`.

**Note:** it is used as a single layer only. Nothing prevents stacking (e.g. a
future logging decorator around a timing decorator), and the structure supports it.

### 7.4 Observer — `SystemMonitor` ⚠️ implemented, not wired

**Intent:** a one-to-many dependency so that when one object changes state, all its
dependents are notified.

| GoF participant | Code |
|---|---|
| Subject | `SystemMonitor` (`src/scheduler/system_monitor.py:12`) |
| Observer | any `Callable[[ClusterState], None]` |
| attach | `subscribe(callback)` |
| notify | inside `check(state)` |
| Subject state | `_seen_dead` diffed against `state.nodes[*].alive` |

**How it was meant to work:** `run_episode` calls `monitor.check(env.state)` at each
decision point (the "uniform trigger"), and subscribers (e.g. a re-planning hook)
react to new failures.

**How it actually works today:**

- `run_episode` accepts `monitor=None`, and **no production caller passes one**
  (`drl_scheduler.py`, `evaluate.run_grid`, `PPOTrainer.evaluate_vs_heft` and
  `instance_viz.schedule_instance` all omit it). It is exercised only in
  `tests/test_scheduler.py` and `tests/test_system_monitor.py`.
- Failure reaction actually happens **inside each strategy** (filter `alive`
  nodes) and in `ClusterEnv.step` (marks a node dead). That is a polling design,
  not an event-driven one.
- The callback receives the whole `ClusterState` but **not the id of the node that
  failed**, and it is invoked once per new failure. A subscriber therefore cannot
  tell which node died without diffing the state itself.

**Verdict:** the structure is correct, but it is currently dormant. For the thesis,
either wire it in (e.g. to log failure events in the eval grid) or describe it as an
extension point rather than an active mechanism.

### 7.5 Factory — Simple / parameterized factory ✅ (not strict GoF Factory Method)

GoF's *Factory Method* defers instantiation to subclasses, and *Abstract Factory*
creates families of related products. Neither appears in the strict sense. What the
codebase has is the closely related **Simple Factory** (a.k.a. parameterized
factory method), in four places:

| Factory | Input | Product | Location |
|---|---|---|---|
| `DAGFactory.create(source, rng, **params)` | `"synthetic"` / `"wfcommons"` | `TaskDAG` | `src/dag_factory/factory.py:15` |
| `make_cluster(rng, n_nodes, beta)` | size, heterogeneity | `list[ComputeNode]` | `src/env/cluster_factory.py:17` |
| `build_strategies(cfg, checkpoints)` | config + checkpoints | `list[(name, strategy)]` | `src/eval/evaluate.py:68` |
| `instance_viz.build_strategy(name, ...)` | `"heft"` … `"rl"` | `BaseSchedulingStrategy` | `app/instance_viz.py:88` |

**Why here:** clients (`ClusterEnv.reset`, `run_grid`, the dashboard) ask for "a
DAG of this kind" or "the strategy named X" without knowing the construction
details: WfCommons parameters, checkpoint loading, encoder dimensions, RNG
injection.

**Deviation and smell:** `DAGFactory.create` dispatches with `if/elif`, so a new
source edits the factory (an OCP violation). Strategy construction exists in **two**
independent factories (`build_strategies` and `build_strategy`) plus a label table,
and they must be kept in sync by hand. A small **registry**
(`dict[str, Callable[..., BaseSchedulingStrategy]]`) would remove both problems.

### 7.6 Prototype — `dataclasses.replace` on frozen configs ✅ idiomatic

**Intent:** create new objects by copying a prototypical instance.

```python
cfg   = dataclasses.replace(base, seed=seed)                         # cmd_train
clean = dataclasses.replace(cfg, noise_std=0.0, failure_rate=0.0)    # _baselines / _validate_rl
cfg   = dataclasses.replace(base_cfg, seed=noise_seed,
                            noise_std=noise_std, failure_rate=failure_rate)  # run_grid
```

The base `Config` loaded from YAML is the prototype. Each regime or seed variant is
a **clone with overrides**. Combined with `frozen=True`, this guarantees that no
run can corrupt another run's configuration. This is Prototype in its Python form:
there is no `clone()` method, but the intent and the participants are the same.

### 7.7 Facade ✅

**Intent:** provide a unified, higher-level interface to a set of interfaces in a
subsystem.

| Facade | Subsystem hidden | Client sees |
|---|---|---|
| `ClusterEnv` | `cost_model`, `placement`, `observation`, `cluster_factory`, `DAGFactory`, `seeding`, `Schedule` | `reset()`, `step()` |
| `TaskDAG` | networkx `DiGraph`, topological sorting, level computation | domain queries |
| `instance_viz.schedule_instance` | `ClusterEnv` + `TimingStrategy` + `run_episode` + alive-node extraction | one call returning `(schedule, info, alive_ids, seconds)` |
| `drl_scheduler.py` CLI | the whole training/evaluation pipeline | `train --seed N` / `eval` |

### 7.8 Composite — PyTorch module tree ✅ inherited from framework

**Intent:** compose objects into tree structures and let clients treat individual
objects and compositions uniformly.

```
TwoHeadPolicy (nn.Module)                ← composite
├── encoder: GNNEncoder (nn.Module)      ← composite
│   ├── input_proj: Linear               ← leaf
│   ├── layers: ModuleList               ← composite
│   │   └── _BiSAGELayer × L             ← composite
│   │       ├── fwd: SAGEConv            ← leaf
│   │       ├── rev: SAGEConv            ← leaf
│   │       └── proj: Linear             ← leaf
│   └── node_mlp: Sequential             ← composite
├── head_task: Sequential
├── head_node: Sequential
└── critic: Sequential
```

`policy.parameters()`, `policy.state_dict()`, `policy.eval()` and `clip_grad_norm_`
treat the whole tree uniformly. `PPOTrainer`, checkpoint save/load and
`load_checkpoints` rely on this. The project uses the pattern; PyTorch provides it.

### 7.9 Template Method — `nn.Module.__call__` → `forward` ✅ inherited from framework

`GNNEncoder` and `_BiSAGELayer` override `forward()`. Calling `self.encoder(...)`
goes through `nn.Module.__call__`, which runs the hook machinery and then calls the
subclass `forward`: the classic "invariant skeleton, overridable step".
`TwoHeadPolicy` does not define `forward`. It exposes named methods instead
(`act_from_tensors`, `evaluate_tensors`, `act_greedy`), which is clearer for a
multi-entry-point actor-critic.

> **Not Template Method:** `run_episode` *looks* like a template (fixed loop,
> varying step), but the varying step is provided by a **composed strategy object**,
> not by a subclass override. That makes it the Context of Strategy. GoF itself
> draws this distinction: Template Method varies by inheritance, Strategy by
> delegation.

### 7.10 Patterns deliberately absent

| Pattern | Why it isn't used / isn't needed |
|---|---|
| **Singleton** | Avoided on purpose. There is no global RNG, config or registry: `Config` is passed explicitly and RNGs are injected via `make_rng`/`derive_rng`, so parallel per-seed processes and tests can't interfere. |
| **Abstract Factory** | There is one product family per factory; nothing needs to create *families* that must vary together. |
| **Builder** | Products (`TaskDAG`, `Observation`, `Config`) are built in one step from complete data. `build_observation` is a function, not a step-wise builder. |
| **Command** | Actions are plain `(task_id, node_id)` tuples. No undo, queueing or logging of actions is needed (the `Schedule` already records them). |
| **State** | Episode phases are simple (`reset` → steps → done) and encoded with `None` checks plus a `done` flag. A State hierarchy would be over-engineering. |
| **Visitor** | No heterogeneous object structure needs double dispatch. |
| **Mediator** | `ClusterEnv` informally centralises interactions, but colleagues don't talk to each other through it. |
| **Chain of Responsibility, Flyweight, Interpreter, Bridge** | No matching problem in the domain. |

---

## 8. Non-GoF Patterns & Idioms

| Idiom | Where | Notes |
|---|---|---|
| **Value Object** | `Task`, `Assignment`, `CostComponents`, `Config`, `EvalConfig`, `WfcommonsParams`, `GanttSegment` | Frozen dataclasses with equality by value; safe to share |
| **Data Transfer Object** | `Observation`, `ObsTensors`, `Transition`, `info` dicts | Pure data moving between layers |
| **Context Object** | `ClusterState` | The bundle of everything a strategy may read |
| **Functional core, imperative shell** | `placement`/`cost_model`/`ranking` (pure) vs `ClusterEnv.step` (commits) | Shared objective evaluator gives reward–baseline parity |
| **Dependency Injection** (constructor) | Policy → trainer, encoder → policy, RNG → `RandomStrategy`, inner → `TimingStrategy` | No container; the CLI is the composition root |
| **Memoisation with weak keys** | `HEFTStrategy._rank_cache`, `CPOPStrategy._cache` | No leak over many DAGs. **Key is incomplete** (see §11.2) |
| **Lazy initialisation / soft dependency** | `PPOTrainer._tb` | Writer created on first use only when enabled |
| **Snapshot** (Memento-like) | `RolloutBuffer` stores `ObsTensors`, not live `Observation` | Protects stored history from later env mutation |
| **Gym environment protocol** | `ClusterEnv.reset/step` | Duck-typed; no `gym` dependency |
| **Pre-sampled randomness keyed by instance** | `noise_eps`, `failure_times` from `derive_rng(seed, "noise|<crc32>")` | Common random numbers across strategies, for paired tests |
| **Layered architecture** | core ← env ← strategies/scheduler ← rl ← eval ← CLI ← app | Dependencies point one way (see `ARCHITECTURE.md` §3) |
| **Masking as type safety** | `−inf` logits in `TwoHeadPolicy` | Invalid actions have exactly zero probability |

---

## 9. How the System Works Together

### 9.1 Layering

```mermaid
flowchart TB
    APP["app/ (Streamlit dashboard)"] -->|subprocess| CLI["drl_scheduler.py (composition root)"]
    APP -->|read-only API| SCHED
    CLI --> EVAL["src/eval"]
    CLI --> RL["src/rl"]
    EVAL --> RL
    EVAL --> SCHED["src/scheduler"]
    RL --> SCHED
    RL --> STRAT
    SCHED --> STRAT["src/strategies"]
    SCHED --> ENV
    STRAT --> ENV["src/env"]
    ENV --> FACT["src/dag_factory"]
    ENV --> CORE["src/core"]
    FACT --> CORE
    STRAT --> CORE
    ALL["src/utils (Config, seeding)"] -.-> ENV & RL & EVAL & CLI
```

### 9.2 One episode — the object choreography

This is the core interaction. Every use of the system (training validation,
evaluation, dashboard) is built on it.

```mermaid
sequenceDiagram
    autonumber
    participant C as Caller (CLI / run_grid / dashboard)
    participant RE as run_episode
    participant E as ClusterEnv
    participant S as ClusterState
    participant St as Strategy (any)
    participant P as placement / cost_model
    participant Sc as Schedule

    C->>RE: run_episode(env, strategy, dag, nodes)
    RE->>E: reset(dag, nodes)
    E->>E: validate node_id==index, node.reset()
    E->>P: compute M_ref, E_ref
    E->>E: sig = crc32(instance), derive noise and failure RNGs
    E->>S: new ClusterState(nodes, dag, ..., noise_eps, failure_times)
    E->>Sc: new Schedule()
    loop until done or deadlock
        RE->>S: dag.ready_set(env.scheduled)
        RE->>St: predict(ready, state)
        St->>P: earliest_start_finish / weighted_cost (read-only)
        St-->>RE: (task_id, node_id)
        RE->>E: step((task_id, node_id))
        E->>E: validate action
        E->>P: weighted_cost (nominal) → reward
        E->>P: earliest_start_finish → start, nominal finish
        E->>E: actual = nominal·(1+ε)
        alt actual_finish > node failure time
            E->>S: node.alive = False (task requeued, reward 0)
        else success
            E->>S: node.free_at_time, task_finish, task_node, sim_time
            E->>Sc: add(Assignment, actual_energy)
        end
        E-->>RE: obs, reward, done, info
    end
    RE-->>C: (Schedule, info)
```

**Key collaboration rules:**

1. **Strategies propose, the env commits.** Strategies only read; `ClusterEnv.step`
   is the single write path.
2. **Plan on nominal, commit on actual.** Rewards and strategy decisions use nominal
   costs (`weighted_cost`, `earliest_start_finish`). The noisy truth is revealed only
   when `step` commits, so no strategy can see the noise in advance.
3. **The objective is computed once.** `weighted_cost` serves both the RL reward and
   the WSG baseline.

### 9.3 Training — `drl_scheduler.py train --seed N`

```mermaid
sequenceDiagram
    autonumber
    participant CLI as cmd_train
    participant Pol as TwoHeadPolicy
    participant T as PPOTrainer
    participant E as ClusterEnv
    participant B as RolloutBuffer
    participant RE as run_episode
    participant RS as RLStrategy / HEFTStrategy

    CLI->>CLI: cfg = replace(load_config(), seed=N), seed torch/np/random
    CLI->>Pol: TwoHeadPolicy(GNNEncoder(H, L), H)
    CLI->>T: PPOTrainer(policy, cfg)
    CLI->>E: ClusterEnv(cfg)
    CLI->>RE: _baselines(): HEFT + Random on fixed validation set (clean cfg)
    loop chunks of eval_interval updates
        CLI->>T: train(env, k)
        loop k updates
            T->>B: collect_rollouts → env.reset() samples a fresh DAG+cluster
            Note over T,E: policy.act_from_tensors → env.step → buffer.add (ObsTensors snapshot)
            T->>B: compute_gae(γ=1, λ)
            T->>T: update(): PPO epochs × minibatches, annealed entropy coef
        end
        CLI->>RE: _validate_rl(): run_episode(env_clean, RLStrategy(policy), val instance)
        RE->>RS: predict → policy.act_greedy
        CLI->>CLI: objective = −(w1·mk/Mref + w2·en/Eref) + w3·balance
        CLI->>T: save_checkpoint if objective improved
        CLI->>CLI: append history row → CSV (incremental), optional TensorBoard
    end
```

Objects reused across the loop: one `TwoHeadPolicy` (mutated by the optimiser,
read by `RLStrategy` during validation), one `ClusterEnv`, and one `PPOTrainer`.
A new `RolloutBuffer` is created for each update.

### 9.4 Evaluation — `drl_scheduler.py eval`

```
cmd_eval
 ├─ load_config + load_eval_config                       (frozen prototypes)
 ├─ load_checkpoints  → [(label, TwoHeadPolicy.eval())]  (Simple Factory)
 └─ run_grid
      ├─ build_dags        → synthetic (DAGFactory.create) + benchmarks (load_from_wfcommons)
      ├─ build_strategies  → HEFT, CPOP, Min-Min, WSG, Random, RLStrategy×K   (created ONCE)
      └─ for noise_std × beta × failures × dag × noise_seed:
            nodes = make_cluster(derive_rng(dag_seed, f"cluster-beta{beta}"), ...)
            cfg   = replace(base_cfg, seed=..., noise_std=..., failure_rate=...)   (Prototype)
            env   = ClusterEnv(cfg)
            for each strategy:
                timed = TimingStrategy(strategy)                                   (Decorator)
                schedule, info = run_episode(env, timed, dag, nodes)               (Strategy context)
                row = compute_run_metrics(...) + regime + completed flag
 → summarize → compare_significance (paired Wilcoxon on (dag, noise_seed)) → CSVs + tables
```

Because noise and failures are keyed by instance signature and seed, every strategy
in the inner loop faces **identical** random draws. That is what makes the paired
Wilcoxon test valid. Note that strategy objects (and their caches) persist across
the whole grid; this is the root of the bug in §11.2.

### 9.5 Dashboard

The Streamlit app reaches the core in two ways:

1. **Process boundary** (training/eval runs): it builds a CLI argv list, then calls
   `run_manager.launch_detached` to start `drl_scheduler.py` in its own session. It
   tracks progress by polling the log file and history CSV. Long runs survive the
   browser tab closing, and the UI never imports torch for those tabs.
2. **In-process, read-only** (instance tab): `DAGFactory` + `make_cluster` →
   `instance_viz.build_strategy` (Simple Factory) → `instance_viz.schedule_instance`
   (Facade over `ClusterEnv` + `TimingStrategy` + `run_episode`) →
   `gantt_segments` → `GanttSegment` view-models → matplotlib.

---

## 10. Object Lifetimes, Ownership & Mutation

| Object | Created by | Lifetime | Mutated by | Shared with |
|---|---|---|---|---|
| `Config` / `EvalConfig` | `load_*` / `replace` | process | **never** (frozen) | everyone |
| `TaskDAG` | `DAGFactory` | as long as referenced | **never** | `ClusterState`, strategy caches (weak) |
| `ComputeNode` list | `make_cluster` | caller-controlled; reused across episodes | `ClusterEnv.reset` (`reset()`), `ClusterEnv.step` (`free_at_time`, `alive`) | `ClusterState.nodes`, `Observation.nodes`, caller |
| `ClusterState` | `ClusterEnv.reset` | one episode | `ClusterEnv.step` | strategies (read), `SystemMonitor` (read) |
| `Schedule` | `ClusterEnv.reset` | one episode, then returned to caller | `ClusterEnv.step` → `add` | caller (metrics) |
| `Observation` | `build_observation` | one step | — (but `nodes` is live) | policy |
| `ObsTensors` | `obs_to_tensors` | one update | — | `Transition` |
| `RolloutBuffer` | `PPOTrainer.collect_rollouts` | one update | `add`, `compute_gae` | `PPOTrainer.update` |
| `TwoHeadPolicy` | composition root | process | optimiser (training) | `PPOTrainer`, `RLStrategy` |
| Strategy objects | `build_strategies` / `build_strategy` / CLI | grid run / call | own caches, RNG | `TimingStrategy` (wrapped) |

**Aliasing hazards and how they are handled:**

1. **`Observation.nodes` is live.** It reflects later env mutations. This is handled
   by converting to `ObsTensors` at the decision point, before the next `step`.
2. **Caller-owned `ComputeNode`s are mutated by the env.** `run_grid` passes the same
   `nodes` list to every strategy. This is safe because `reset()` restores
   `free_at_time = 0` and `alive = True` at the start of each episode. The pattern
   is correct but implicit; a caller that inspects `nodes` *after* an episode sees
   the final state of the last strategy that ran.
3. **Strategy instances outlive episodes.** Their caches carry over from one episode
   to the next. Keying them correctly is essential (§11.2).

---

## 11. Design Assessment: Strengths, Issues & Recommendations

### 11.1 Strengths

1. **Fairness through structure.** The Strategy pattern + single `run_episode` +
   single `ClusterEnv.step` + single `weighted_cost` mean the comparison is fair by
   construction, not by convention.
2. **Small, shallow, testable object model.** There is one domain hierarchy of depth
   one, every collaborator is injected, and the math is pure. The 56 test modules
   can construct any class in isolation.
3. **Immutability where it matters.** Frozen configs and value objects, combined with
   `dataclasses.replace`, make cross-run contamination impossible.
4. **Deterministic, isolated randomness.** No Singleton RNG; streams are derived per
   concern and per instance (common random numbers for paired statistics).
5. **Clean adapters at both boundaries.** WfFormat → `TaskDAG` on the input side, and
   policy → strategy on the learning side.
6. **Invariants enforced at construction** (`TaskDAG`, `ClusterEnv.reset`), so
   invalid states can't be represented.

### 11.2 Issues found

#### ❗ Issue 1 — Rank caches keyed only by DAG (confirmed bug, affects eval results)

**Where:** `HEFTStrategy._ranks` (`src/strategies/heft.py:19`),
`CPOPStrategy._structure` (`src/strategies/cpop.py:39`), and their use in `run_grid`
(`src/eval/evaluate.py:91-110`).

**What:** `upward_rank(dag, nodes)` and `downward_rank(dag, nodes)` average execution
and communication costs **over the cluster**, and `critical_path_processor` picks a
node id **from the cluster**. The caches are `WeakKeyDictionary[TaskDAG, …]`, keyed
on the DAG alone. `run_grid` builds the strategy list **once** and loops
`noise_std → beta → failures → dag`, reusing the same DAG objects with a **different
cluster per β**. The first β visited (2.0) fills the cache, and every later β
(5.0, 10.0) silently reuses ranks and the critical-path processor computed for the
β = 2 cluster.

**Evidence** (reproduction script, 10 held-out synthetic DAGs of 40 tasks, warming
each strategy on the β = 2 cluster and then running on the β = 10 cluster, compared
with a fresh instance):

```
instances (of 10) where reused instance differs from fresh: {'heft': 5, 'cpop': 8}
seed 100006 cpop: stale-cache makespan 15.320 vs fresh 6.897
seed 100005 cpop: stale-cache makespan 11.013 vs fresh 7.577
seed 100001 cpop: stale-cache makespan  6.793 vs fresh 4.923
seed 100008 heft: stale-cache makespan  3.604 vs fresh 3.697
```

**Impact:** HEFT and CPOP rows for β ∈ {5, 10} in `eval_runs.csv`/`eval_summary.csv`
are not true HEFT/CPOP on those clusters. CPOP is affected most, because a stale
critical-path processor can pin the whole critical path to a slow node. The
direction is not consistent (sometimes better, sometimes worse), so RL-vs-baseline
p-values for those regimes are unreliable. Training validation (`_baselines`) and
the dashboard are **not** affected: they use distinct DAGs or fresh strategy
instances.

**Fix options (in order of preference):**

- Key the cache on `(dag, cluster identity)`, e.g. a nested
  `WeakKeyDictionary[TaskDAG, dict[tuple[int, ...], ranks]]` keyed by
  `tuple(id(n) for n in state.nodes)`, or by a signature of node speeds and
  bandwidths.
- Or construct strategies **per (instance, β)** inside `run_grid`.
- Add a regression test: one strategy instance on the same DAG with two different
  clusters must match two fresh instances.

#### Issue 2 — Observer (`SystemMonitor`) is dormant

No production call passes `monitor=` to `run_episode`. The callback signature
carries no failed-node id. Either wire it in (e.g. to record failure events per run
in the eval grid) or describe it in the thesis as an extension point.

#### Issue 3 — Strategy construction duplicated; factories not open for extension

`evaluate.build_strategies`, `instance_viz.build_strategy` and
`instance_viz.STRATEGY_LABELS` each enumerate the strategy set, and
`DAGFactory.create` uses `if/elif`. **Recommendation:** a single registry in
`src/strategies/__init__.py`:

```python
STRATEGY_REGISTRY: dict[str, Callable[[StrategyDeps], BaseSchedulingStrategy]] = {
    "heft": lambda d: HEFTStrategy(),
    "cpop": lambda d: CPOPStrategy(),
    "min_min": lambda d: MinMinStrategy(),
    "wsg": lambda d: WeightedSumGreedyStrategy(d.w1, d.w2),
    "random": lambda d: RandomStrategy(d.rng),
}
```

The same approach would work for DAG sources (`{"synthetic": ..., "wfcommons": ...}`).

#### Issue 4 — `PPOTrainer` has too many responsibilities

It does optimisation, rollout collection, HEFT benchmarking (`evaluate_vs_heft`,
now superseded by `_validate_rl`), checkpoint I/O and TensorBoard logging.
**Recommendation:** keep `collect_rollouts`/`update`/`train` in the trainer, and
move validation (`_validate_rl`, `_baselines`, `evaluate_vs_heft`) into an
`RLValidator` in `src/eval` and logging into a small `MetricsLogger`. This is
optional for a thesis codebase, but it would make the class diagram cleaner.

#### Issue 5 — Mutable context passed to strategies

Strategies receive the live, mutable `ClusterState`. A read-only `typing.Protocol`
(`ClusterView`) exposing only what strategies read would make "strategies never
mutate" a checked property rather than a convention.

#### Minor observations

| # | Observation | Location |
|---|---|---|
| a | `RLStrategy.predict` ignores `ready` and re-derives it from `state.task_finish` (equivalent today, implicit coupling) | `src/rl/rl_strategy.py:17` |
| b | `DAGFactory.load_from_wfcommons` defaults `config_path="config.yaml"`; `build_dags` doesn't pass the CLI `--config`, so a different config's `wfcommons:` block is ignored (latent: both configs currently match) | `src/dag_factory/factory.py:39`, `src/eval/evaluate.py:49` |
| c | `RandomStrategy` shares one RNG across the whole grid, so its draws depend on loop order (still deterministic, but adding a regime changes later Random results) | `src/eval/evaluate.py:77` |
| d | `Schedule.n_nodes` is stored but never read | `src/core/schedule.py:16` |
| e | `utils.normalization.safe_div` has no production caller | `src/utils/normalization.py:4` |
| f | Three config loaders (`load_config`, `load_eval_config`, `load_wfcommons_params`) each reopen and parse the same YAML | `src/utils`, `src/eval`, `src/dag_factory` |

### 11.3 Summary table

| Area | Grade | Comment |
|---|---|---|
| Abstraction & polymorphism | ★★★★★ | One narrow interface carries the whole methodology |
| Encapsulation | ★★★★☆ | Strong for `TaskDAG`/env; convention-only for `ClusterState` |
| Inheritance discipline | ★★★★★ | Shallow, interface-only |
| Composition / DI | ★★★★★ | Everything that varies is injected |
| Immutability | ★★★★★ | Frozen configs and value objects, Prototype via `replace` |
| Open/Closed | ★★★☆☆ | Strategies yes; factories and registries no |
| Correctness of stateful caches | ★★☆☆☆ | Incomplete cache key (Issue 1) |

---

## Appendix A — Class Index

| Class | File:line | Bases | Patterns / roles |
|---|---|---|---|
| `TaskClass` | `src/core/task.py:7` | `Enum` | — |
| `Task` | `src/core/task.py:14` | — (frozen) | Value Object |
| `NodeType` | `src/core/compute_node.py:9` | `Enum` | — |
| `ComputeNode` | `src/core/compute_node.py:17` | — | Entity |
| `TaskDAG` | `src/core/dag.py:10` | — | Facade/Adapter over networkx |
| `Assignment` | `src/core/schedule.py:7` | — (frozen) | Value Object |
| `Schedule` | `src/core/schedule.py:15` | — | Append-only aggregate |
| `ClusterState` | `src/env/placement.py:12` | — | Strategy context data |
| `CostComponents` | `src/env/placement.py:25` | — (frozen) | Value Object |
| `Observation` | `src/env/observation.py:63` | — | DTO |
| `ClusterEnv` | `src/env/cluster_env.py:17` | — | Facade; Gym protocol |
| `BaseSchedulingStrategy` | `src/strategies/base.py:8` | `ABC` | **Strategy** (interface) |
| `HEFTStrategy` | `src/strategies/heft.py:15` | `BaseSchedulingStrategy` | ConcreteStrategy; memoisation |
| `CPOPStrategy` | `src/strategies/cpop.py:33` | `BaseSchedulingStrategy` | ConcreteStrategy; memoisation |
| `MinMinStrategy` | `src/strategies/min_min.py:7` | `BaseSchedulingStrategy` | ConcreteStrategy |
| `WeightedSumGreedyStrategy` | `src/strategies/weighted_sum_greedy.py:12` | `BaseSchedulingStrategy` | ConcreteStrategy |
| `RandomStrategy` | `src/strategies/random_strategy.py:9` | `BaseSchedulingStrategy` | ConcreteStrategy; injected RNG |
| `SystemMonitor` | `src/scheduler/system_monitor.py:12` | — | **Observer** (subject) |
| `_BiSAGELayer` | `src/rl/gnn_encoder.py:9` | `nn.Module` | Composite node; Template Method (`forward`) |
| `GNNEncoder` | `src/rl/gnn_encoder.py:31` | `nn.Module` | Composite; Template Method (`forward`) |
| `TwoHeadPolicy` | `src/rl/policy.py:20` | `nn.Module` | Composite root; adaptee of `RLStrategy` |
| `ObsTensors` | `src/rl/obs_tensors.py:15` | — | DTO / snapshot |
| `Transition` | `src/rl/rollout_buffer.py:13` | — | DTO |
| `RolloutBuffer` | `src/rl/rollout_buffer.py:23` | — | Collection with GAE |
| `PPOTrainer` | `src/rl/ppo_trainer.py:21` | — | Service; lazy init |
| `RLStrategy` | `src/rl/rl_strategy.py:13` | `BaseSchedulingStrategy` | **Adapter** + ConcreteStrategy |
| `DAGFactory` | `src/dag_factory/factory.py:13` | — | **Simple Factory** |
| `WfcommonsParams` | `src/dag_factory/wfcommons_config.py:9` | — (frozen) | Value Object |
| `EvalConfig` | `src/eval/eval_config.py:9` | — (frozen) | Value Object; Prototype source |
| `TimingStrategy` | `src/eval/metrics.py:63` | `BaseSchedulingStrategy` | **Decorator** |
| `Config` | `src/utils/config.py:9` | — (frozen) | Value Object; **Prototype** source |
| `GanttSegment` | `app/instance_viz.py:36` | — (frozen) | View-model |

## Appendix B — Pattern-to-Code Map

| Pattern | Role | Code |
|---|---|---|
| Strategy | Interface | `src/strategies/base.py:8` |
| | Concrete | `heft.py:15`, `cpop.py:33`, `min_min.py:7`, `weighted_sum_greedy.py:12`, `random_strategy.py:9`, `src/rl/rl_strategy.py:13`, `src/eval/metrics.py:63` |
| | Context | `src/scheduler/task_scheduler.py:11` (`run_episode`) |
| Adapter | Object adapter | `src/rl/rl_strategy.py:13` |
| | Functional adapter | `src/dag_factory/wfcommons_adapter.py:52`, `src/rl/obs_tensors.py:24` |
| Decorator | Decorator | `src/eval/metrics.py:63` |
| | Use sites | `src/eval/evaluate.py:111`, `app/instance_viz.py:131` |
| Observer | Subject | `src/scheduler/system_monitor.py:12` |
| | Trigger | `src/scheduler/task_scheduler.py:29` |
| Simple Factory | DAGs | `src/dag_factory/factory.py:15` |
| | Clusters | `src/env/cluster_factory.py:17` |
| | Strategies | `src/eval/evaluate.py:68`, `app/instance_viz.py:88` |
| Prototype | Clone-with-overrides | `drl_scheduler.py:60,85,122`, `src/eval/evaluate.py:103` |
| Facade | Simulator | `src/env/cluster_env.py:17` |
| | Graph | `src/core/dag.py:10` |
| | Dashboard | `app/instance_viz.py:131` |
| Composite | Module tree | `src/rl/policy.py:20` → `src/rl/gnn_encoder.py:31` → `:9` |
| Template Method | `forward` hooks | `src/rl/gnn_encoder.py:24`, `:42` |
