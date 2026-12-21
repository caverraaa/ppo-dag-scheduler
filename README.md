# ppo-dag-scheduler

**Multi-criteria task scheduling for heterogeneous computing systems with deep reinforcement learning.**

A two-head PPO agent with a GraphSAGE graph encoder learns to map the tasks of a DAG
onto a heterogeneous cluster (CPU / GPU / FPGA / TPU), balancing **makespan**, **energy**
and **load balance** at the same time. Its step reward telescopes exactly into the
evaluation objective, so the agent optimizes precisely what it is judged on. It is benchmarked
against classical list-scheduling heuristics (HEFT, CPOP, Min-Min) and a weighted greedy
baseline on identical instances, with paired statistical tests.

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-2.5%2B-3C2179)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-228%20passed-2ea44f)

> Master's thesis project, Donbas State Engineering Academy (DSEA), 2026:
> *“Research of methods, models and information technologies for developing an optimizing task
> scheduler for heterogeneous computing systems using reinforcement learning”.*
>
> In the thesis and the publication the software is called **SmartDAG Scheduler**.

---

## Contents

- [Key results](#key-results)
- [The problem](#the-problem)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Reproducing the thesis experiments](#reproducing-the-thesis-experiments)
- [Project structure](#project-structure)
- [Design diagrams](#design-diagrams)
- [Testing](#testing)
- [Documentation](#documentation)
- [Author and publication](#author-and-publication)

---

## Key results

Held-out evaluation over 18 regimes (duration noise σ × heterogeneity β × node failures),
5 independently trained agents, all strategies scheduling exactly the same instances.
Values are geometric means of the ratio to HEFT (**lower is better** for time and energy,
**higher is better** for balance).

| Strategy | Synthetic graphs (20–60 tasks)<br>makespan · energy · balance | WfCommons workflows (Blast, 1000Genome, Montage)<br>makespan · energy · balance |
|---|:---:|:---:|
| **RL (PPO + GraphSAGE)** | 1.252 · **0.795** · 0.614 | 1.467 · **0.915** · 0.599 |
| Weighted-sum greedy (WSG) | 1.223 · 0.792 · 0.621 | 1.367 · 0.960 · 0.512 |
| Min-Min | 1.183 · 0.902 · 0.740 | 1.374 · 0.964 · 0.501 |
| CPOP | 1.545 · 1.136 · 0.499 | 1.443 · 1.040 · 0.485 |
| HEFT (reference) | 1 · 1 · 1 | 1 · 1 · 1 |

![Time–energy trade-off relative to HEFT](docs/img/pareto_time_energy.png)

- **Energy.** The agent uses **20.5 % less energy than HEFT on synthetic graphs** and
  **8.5 % less on WfCommons workflows**. The saving grows with graph size: 12.2 % at 20 tasks,
  20.8 % at 40 and 27.8 % at 60.
- **The price is time.** HEFT optimizes makespan only, so the agent's schedules are about 25 %
  longer on synthetic graphs. This is a deliberate trade-off set by the reward weights, not a
  failure to learn.
- **Where the energy comes from.** The agent puts 30 % of tasks on the power-hungry GPU/TPU
  nodes, against 46 % for HEFT, and moves the rest to FPGA and CPU.
- **Dominance.** On synthetic graphs the agent beats CPOP on all three criteria at once.
- **Robustness.** With duration noise σ = 0.2 the agent's makespan degrades by 1.8 %,
  against 3.2 % for HEFT.
- **Honest caveat.** The weighted greedy baseline, which optimizes the same objective, comes
  close on synthetic graphs. The agent's advantage over it shows on the unseen WfCommons
  workflows (energy 0.915 vs 0.960, balance 0.599 vs 0.512).

![Where the energy saving comes from](docs/img/energy_saving_origin.png)

---

## The problem

A program is a **DAG of tasks**: vertices are tasks, edges are data dependencies labelled with
the volume to transfer. The **cluster** has nodes of different types. The same task runs at a
different speed and draws different power on each type. The scheduler decides **which node runs
each task and in what order**. The result is a schedule, judged by makespan, energy and load
balance, and these three criteria conflict.

![What, who, where and when](docs/img/scheduling.png)

| Task graph | Heterogeneous cluster |
|:---:|:---:|
| <img src="docs/img/task_graph.png" width="330"> | <img src="docs/img/cluster.png" width="470"> |

Units: time in seconds, data in MB, memory in GB, power in W, energy in J.

---

## How it works

### Reinforcement learning formulation

The scheduler is an agent and the simulated cluster is its environment. At every decision point
the agent sees the ready tasks and the state of the nodes, picks a **(task, node)** pair and gets
a reward. One graph is one episode.

![RL loop](docs/img/rl_loop.png)

The step reward is the negative increase of a weighted cost, so the episode return telescopes
exactly to the objective the agent is evaluated on:

$$
r_t = -\left(w_1\frac{\Delta C}{M_{ref}} + w_2\frac{\Delta E}{E_{ref}}\right),\qquad
G=\sum_{t=1}^{N} r_t = -\left(w_1\frac{C_{max}}{M_{ref}} + w_2\frac{E}{E_{ref}}\right) + w_3\Lambda
$$

with $w_1 = 1.0$, $w_2 = 0.3$, $w_3 = 0.2$. Here $C_{max}$ is the makespan, $E$ the total
energy, $\Lambda = 1-\sigma_b/\mu_b$ the load-balance index added at the last step, and
$M_{ref}$, $E_{ref}$ are per-instance lower bounds used as normalizers: the critical path
with every task on its fastest node, and the sum of each task's minimum energy.

### Agent architecture

- **Encoder.** A bidirectional GraphSAGE network (2 layers × 64, forward and reverse edges)
  turns task and node features into task embeddings plus a graph context vector.
- **Two-head autoregressive policy**, $\pi(a\mid s)=\pi_\tau(\tau\mid s)\cdot\pi_\nu(\nu\mid s,\tau)$.
  The first head picks a task, the second picks a node for that task. Invalid choices are
  masked out, so every action is feasible.
- **Critic and PPO.** A value critic $V(s)$ estimates the state value. The networks are trained
  with PPO (clip ε = 0.2), GAE (γ = 1, λ = 0.95) and an entropy bonus annealed from 0.1 to 0.02.
  The PPO implementation is written from scratch, with no RL framework.

![Agent architecture](docs/img/architecture.png)

### Training

One epoch generates 8 fresh random graphs (30 tasks each) and clusters, collects one episode per
graph, then makes one PPO update. The thesis models ran for 3000 epochs, which is 24 000 unique
graphs. Every 50 epochs the agent is validated against HEFT on 10 held-out graphs and the best
checkpoint is kept. Final testing uses graphs the agent has never seen.

![Training method](docs/img/training_method.png)

The curves below are the median and range over 5 seeds. Most of the gain comes within the
first ~1000 epochs.

![Training curves](docs/img/training_curves.png)

### Baselines

| Strategy | Idea |
|---|---|
| **HEFT** | Rank tasks by upward rank, place each on the node with the earliest finish time. Reference. |
| **CPOP** | Keep the critical path on one processor, list-schedule the rest. |
| **Min-Min** | Repeatedly pick the (task, node) pair with the globally smallest finish time. |
| **Weighted-sum greedy (WSG)** | Myopically minimize the same weighted objective the agent is rewarded on. |
| **Random** | Sanity floor. |

All strategies implement one `BaseSchedulingStrategy` interface and run through the same
scheduler loop and environment, so the comparison is fair by construction.

---

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/caverraaa/ppo-dag-scheduler.git
cd ppo-dag-scheduler
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # CPU-only torch: pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

Train one agent and run the evaluation grid with the small development config:

```bash
python drl_scheduler.py train --seed 0     # -> models/rl_seed0.pth, results/train_history_seed0.csv
python drl_scheduler.py eval               # -> results/eval_runs.csv, eval_summary.csv, eval_significance.csv
```

Open the research dashboard:

```bash
streamlit run app/streamlit_app.py
```

The dashboard has four tabs: configuration, launching training and evaluation (with live
progress), results (learning curves, strategy comparison filtered by regime, Pareto chart) and a
single-instance view with the DAG and a Gantt chart. **The dashboard UI is in Ukrainian.**

Optional TensorBoard logging: set `tensorboard: true` in the config and `pip install tensorboard`.
Scalars go to `runs/seed{seed}`.

---

## Reproducing the thesis experiments

`config.thesis.yaml` holds the full settings: 3000 updates × 8 episodes, entropy annealing,
validation every 50 updates, and the full evaluation grid. The grid is σ ∈ {0, 0.1, 0.2},
β ∈ {2, 5, 10}, failures off/on, 30 synthetic graphs of 20/40/60 tasks, 3 WfCommons workflows
and 5 noise seeds.

```bash
for s in 0 1 2 3 4; do python drl_scheduler.py --config config.thesis.yaml train --seed $s; done
python drl_scheduler.py --config config.thesis.yaml eval
```

The repository ships the artifacts of the thesis run, so the dashboard and the evaluation can
be explored without retraining:

- `models/rl_seed{0..4}.pth`: the five trained agents (best checkpoints);
- `results/train_history_seed*.csv`: training and validation curves;
- `results/eval_runs.csv`, `eval_summary.csv`, `eval_significance.csv`: every evaluation run,
  per-regime summaries and paired Wilcoxon tests.

Running the commands above overwrites them. Every run is seeded (`torch`, `numpy` and `random`
are seeded from `--seed`, and instance generation uses isolated RNG streams). The WfCommons
workflows are committed as frozen JSON in [`dag_benchmarks/`](dag_benchmarks/README.md).

---

## Project structure

```
├── drl_scheduler.py         # CLI: train / eval
├── config.yaml              # small development config
├── config.thesis.yaml       # full thesis configuration
├── src/
│   ├── core/                # Task, ComputeNode, TaskDAG, Schedule
│   ├── dag_factory/         # DAGFactory: synthetic generator + WfCommons adapter
│   ├── env/                 # ClusterEnv simulator, cost model, observations, cluster factory
│   ├── strategies/          # HEFT, CPOP, Min-Min, WSG, Random (+ shared ranking)
│   ├── scheduler/           # scheduling loop, SystemMonitor (failure observer)
│   ├── rl/                  # GraphSAGE encoder, two-head policy, rollout buffer + GAE, PPO trainer
│   ├── eval/                # regime-grid runner, metrics, Wilcoxon significance tests
│   └── utils/               # typed config, seeding, normalization
├── app/                     # Streamlit dashboard (presentation layer only)
├── dag_benchmarks/          # frozen WfCommons workflows (Blast, 1000Genome, Montage)
├── models/                  # trained agents from the thesis run (5 seeds)
├── results/                 # training curves and evaluation results of the thesis run
├── tools/gen_wfcommons.py   # optional benchmark generator
├── tests/                   # pytest suite
└── docs/                    # architecture docs and diagrams
```

Design patterns used: **Factory** (graphs and clusters), **Strategy** (all schedulers, heuristic
and RL), **Observer** (node-failure monitoring), **Adapter** (WfCommons → `TaskDAG`, trained
policy → strategy).

---

## Design diagrams

<details>
<summary><b>Functional model (SADT / IDEF0)</b></summary>

![SADT context diagram](docs/img/sadt_context.png)
![SADT decomposition](docs/img/sadt_decomposition.png)

</details>

<details>
<summary><b>Mathematical model</b></summary>

![Mathematical model](docs/img/math_model.png)

</details>

<details>
<summary><b>UML: use cases</b></summary>

![Use case diagram](docs/img/uml_use_case.png)

</details>

<details>
<summary><b>UML: class diagrams (domain and software)</b></summary>

![Domain class diagram](docs/img/uml_class_domain.png)
![Software class diagram](docs/img/uml_class_software.png)

</details>

<details>
<summary><b>UML: sequence diagrams (training and evaluation)</b></summary>

![Sequence: training](docs/img/uml_sequence_training.png)
![Sequence: evaluation](docs/img/uml_sequence_evaluation.png)

</details>

<details>
<summary><b>UML: activity and components</b></summary>

![Activity diagram](docs/img/uml_activity.png)
![Component diagram](docs/img/uml_components.png)

</details>

<details>
<summary><b>More results</b></summary>

Ratios to HEFT, synthetic vs WfCommons:

![Ratios to HEFT](docs/img/ratios_vs_heft.png)

Effect of the heterogeneity coefficient β:

![Heterogeneity](docs/img/heterogeneity_beta.png)

Makespan degradation under duration noise and node failures:

![Robustness](docs/img/robustness.png)

</details>

<details>
<summary><b>Background: classification of scheduling methods</b></summary>

![Methods classification](docs/img/methods_classification.png)

</details>

---

## Testing

```bash
pytest                 # 228 tests; live wfcommons-library tests are deselected by default
pytest -m wfcommons    # optional integration tests (needs the wfcommons package)
ruff check .
```

The tests cover the simulator invariants (fairness, telescoping reward, earliest-finish-time
placement, action masking, GAE), every strategy, the PPO trainer and the dashboard. The
dashboard is tested headlessly through `streamlit.testing`.

---

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): architecture and technical reference
  (layers, domain model, algorithms and invariants, control flow, configuration).
- [`docs/OOP_STRUCTURE.md`](docs/OOP_STRUCTURE.md): every class, its responsibilities and the
  design patterns.
- [`SmartDAG_Scheduler_TZ.md`](SmartDAG_Scheduler_TZ.md): the project specification. The
  `TZ §…` markers in the code docstrings point to its sections.

---

## Author and publication

**Oleh Khyzhniak**, group KN-25-2m, Department of Computer Information Technologies,
Donbas State Engineering Academy, Ukraine.
Supervisor: **Svitlana Malyhina**, PhD (Engineering), Associate Professor.

The results were presented at the 10th International Scientific and Practical Conference
(Brussels, Belgium, December 6–8, 2026) and published as a conference abstract:

> Малигіна С. В., Хижняк О. М. Дослідження та аналіз методів оптимізуючого планування задач
> для гетерогенних обчислювальних систем на основі навчання з підкріпленням.
> *Scientific Collection “InterConf”*, No. 320: Proceedings of the 10th International Scientific
> and Practical Conference (Brussels, Belgium, December 6–8, 2026). Published December 6, 2026.
> Pp. 392–394. ISBN 978-2-8037-1533-6.
> DOI of the issue: [10.51582/interconf.2026.320](https://doi.org/10.51582/interconf.2026.320)
>
> English: S. V. Malyhina, O. M. Khyzhniak. *Research and analysis of methods of optimizing
> task scheduling for heterogeneous computing systems based on reinforcement learning*
> (in Ukrainian).

© 2026 Oleh Khyzhniak. All rights reserved.
