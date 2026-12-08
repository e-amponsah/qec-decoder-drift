"""
src/training/protocol.py

Shared training protocol for the supervised decoders (GNN, Transformer).
Every decoder in the benchmark is trained with the same rules, so
differences between decoders come from the architectures, not from
training details.

  * Per-step learning-rate schedule: linear warm-up, then cosine decay to
    eta_min over the full planned run (max_epochs). Warm-up prevents
    early-epoch loss spikes.
  * Exponential moving average (EMA) of the weights. Validation and saved
    checkpoints use the EMA weights, which smooths epoch-to-epoch
    fluctuations in validation LER.
  * Per-channel model selection. The Z and X models are independent, so each
    keeps its own best checkpoint (selecting on the combined LER can throw
    away a better model in one channel).
  * Early stopping only after min_epochs, so the cosine schedule reaches its
    low-learning-rate phase before training can stop.

All four are switchable from configs/base_config.yaml -> training.
"""

from __future__ import annotations

import copy
import math
import os
from contextlib import contextmanager
from typing import Dict

import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


DEFAULTS = dict(
    warmup_steps=500,        # optimizer steps of linear warm-up (0 = off)
    ema_decay=0.999,         # EMA decay per optimizer step (0 = off)
    per_channel_best=True,   # keep the best Z and X models independently
    min_epochs_frac=0.6,     # no early stop before this fraction of max_epochs
    eta_min_ratio=0.01,      # final LR = ratio * initial LR
)


def protocol_from_cfg(cfg: dict) -> dict:
    out = dict(DEFAULTS)
    out.update((cfg or {}).get("training", {}) or {})
    return out


def build_scheduler(optimizer, total_steps: int, warmup_steps: int, eta_min_ratio: float) -> LambdaLR:
    """Per optimizer-step schedule: linear warm-up then cosine to eta_min_ratio."""
    total_steps = max(1, total_steps)
    warmup_steps = max(0, min(warmup_steps, total_steps - 1))

    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        t = min(max(t, 0.0), 1.0)
        return eta_min_ratio + (1 - eta_min_ratio) * 0.5 * (1 + math.cos(math.pi * t))

    return LambdaLR(optimizer, factor)


def build_ema(model: torch.nn.Module, decay: float):
    if not decay:
        return None
    return AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True)


@contextmanager
def ema_weights(pairs):
    """
    Temporarily load EMA weights into the live models (for validation and
    saving), then restore the training weights. `pairs` = [(model, ema), ...];
    an ema of None is skipped.
    """
    saved = []
    for model, ema in pairs:
        if ema is None:
            saved.append(None)
            continue
        saved.append(copy.deepcopy(model.state_dict()))
        model.load_state_dict(ema.module.state_dict())
    try:
        yield
    finally:
        for (model, ema), state in zip(pairs, saved):
            if state is not None:
                model.load_state_dict(state)


class ChannelSelector:
    """
    Tracks the best validation LER per channel, saves checkpoints and decides
    when to stop.

    per_channel=True : Z and X models are saved independently when each
                       improves; stop when neither has improved for
                       `patience` epochs (after min_epochs).
    per_channel=False: save both on the best combined LER.
    """

    def __init__(self, models: Dict[str, torch.nn.Module], paths: Dict[str, str],
                 patience: int, min_epochs: int, per_channel: bool = True):
        self.models, self.paths = models, paths
        self.patience, self.min_epochs, self.per_channel = patience, min_epochs, per_channel
        self.best = {ch: float("inf") for ch in models}
        self.best_epoch = {ch: 0 for ch in models}
        self.stale = {ch: 0 for ch in models}
        self.best_combined = float("inf")
        self.best_combined_epoch = 0
        for p in paths.values():
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)

    def _save(self, ch: str) -> None:
        torch.save(self.models[ch].state_dict(), self.paths[ch])
        print(f"  Saved {ch.upper()} → {self.paths[ch]}")

    def update(self, epoch: int, ler: Dict[str, float], ler_combined: float) -> None:
        if self.per_channel:
            for ch, v in ler.items():
                if v < self.best[ch]:
                    self.best[ch], self.best_epoch[ch], self.stale[ch] = v, epoch, 0
                    self._save(ch)
                else:
                    self.stale[ch] += 1
        else:
            if ler_combined < self.best_combined:
                self.best_combined, self.best_combined_epoch = ler_combined, epoch
                for ch in self.models:
                    self.best[ch], self.best_epoch[ch], self.stale[ch] = ler[ch], epoch, 0
                    self._save(ch)
            else:
                for ch in self.models:
                    self.stale[ch] += 1

    def should_stop(self, epoch: int) -> bool:
        if epoch < self.min_epochs:
            return False
        return all(s >= self.patience for s in self.stale.values())

    def summary(self) -> str:
        z, x = self.best.get("z", float("nan")), self.best.get("x", float("nan"))
        comb = 1 - (1 - z) * (1 - x)
        return (f"best val LER_z={z:.4f} @ epoch {self.best_epoch.get('z')} | "
                f"LER_x={x:.4f} @ epoch {self.best_epoch.get('x')} | combined of bests={comb:.4f}")
