"""Tests for the OPTIONAL, gated TensorBoard logging (Priority 2).

Covers the testable seams only: the config flag and the trainer's no-op / graceful
gating. The actual scalar-writing path needs the `tensorboard` package installed,
so it is not asserted here. Flag off => zero behaviour change, no hard dependency.
"""

import dataclasses
import sys

import yaml

from src.rl.gnn_encoder import GNNEncoder
from src.rl.policy import TwoHeadPolicy
from src.rl.ppo_trainer import PPOTrainer
from src.utils.config import load_config


def _trainer(tensorboard: bool) -> PPOTrainer:
    cfg = dataclasses.replace(load_config("config.yaml"), tensorboard=tensorboard, seed=123)
    policy = TwoHeadPolicy(
        GNNEncoder(hidden=cfg.gnn_hidden, layers=cfg.gnn_layers), hidden=cfg.gnn_hidden
    )
    return PPOTrainer(policy, cfg)


# --- config flag -----------------------------------------------------------


def test_config_tensorboard_defaults_false():
    assert load_config("config.yaml").tensorboard is False


def test_config_reads_tensorboard_true(tmp_path):
    with open("config.yaml", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["tensorboard"] = True
    path = tmp_path / "tb.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_config(str(path)).tensorboard is True


# --- trainer gating --------------------------------------------------------


def test_log_scalars_is_noop_when_disabled(tmp_path, monkeypatch):
    trainer = _trainer(tensorboard=False)  # loads config.yaml from repo root
    monkeypatch.chdir(tmp_path)  # any accidental writer would land here
    trainer.log_scalars(5, {"mk/HEFT": 1.1, "entropy": 2.0})
    trainer.close()
    assert not (tmp_path / "runs").exists()  # no writer, no event files


def test_log_scalars_degrades_gracefully_without_tensorboard(tmp_path, monkeypatch):
    trainer = _trainer(tensorboard=True)
    # Simulate tensorboard not being installed even though the flag is on.
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", None)
    monkeypatch.chdir(tmp_path)
    trainer.log_scalars(0, {"mk/HEFT": 1.0})  # must not raise
    trainer.close()
    assert not (tmp_path / "runs").exists()
