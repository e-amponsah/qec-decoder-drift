"""
src/training/resume.py

Resumable training (for batch systems with time limits).

After every epoch the trainer writes <save_dir>/<run_name>_last.pt with
everything needed to continue exactly where it stopped: model, optimizer,
scheduler, AMP-scaler and EMA states for both channels, the model-selection
state, the training history, and the random state of a StimStream (and of a
PoolConditioner), so the resumed data sequence is the one the run would have
seen. The file is written atomically (temp file + rename), so a job killed
mid-write never leaves a broken checkpoint.

A time budget (max_hours) makes the trainer stop cleanly after the epoch
that would cross it; train_all.py then exits with REQUEUE_EXIT_CODE so an
batch job that is requeued on that exit code (e.g. HTCondor's
`on_exit_remove = (ExitCode != 85)`) resumes by itself.
"""
from __future__ import annotations

import os
from typing import Optional

import torch

REQUEUE_EXIT_CODE = 85


def last_state_path(save_dir: str, run_name: str) -> str:
    return os.path.join(save_dir, f"{run_name}_last.pt")


def _rng_state(obj) -> Optional[dict]:
    rng = getattr(obj, "rng", None)
    return rng.bit_generator.state if rng is not None else None


def _set_rng_state(obj, state) -> None:
    if state is not None and getattr(obj, "rng", None) is not None:
        obj.rng.bit_generator.state = state


def save_state(path: str, epoch: int, parts: dict, selector, history: dict, stream=None, conditioner=None) -> None:
    """parts: name -> object with state_dict() (None entries skipped)."""
    state = {
        "epoch": epoch,
        "parts": {k: v.state_dict() for k, v in parts.items() if v is not None},
        "selector": {k: getattr(selector, k) for k in ("best", "best_epoch", "stale", "best_combined",
                                                       "best_combined_epoch")},
        "history": history,
        "stream": {"rng": _rng_state(stream), "epoch": getattr(stream, "epoch", None)} if stream is not None else None,
        "conditioner": {"rng": _rng_state(conditioner)} if conditioner is not None else None,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_state(path: str, parts: dict, selector, stream=None, conditioner=None, map_location=None):
    """Restore everything saved by save_state; returns (last_epoch, history)."""
    state = torch.load(path, map_location=map_location, weights_only=False)
    for k, v in parts.items():
        if v is not None and k in state["parts"]:
            v.load_state_dict(state["parts"][k])
    for k, v in state["selector"].items():
        setattr(selector, k, v)
    if stream is not None and state.get("stream"):
        _set_rng_state(stream, state["stream"]["rng"])
        if state["stream"].get("epoch") is not None:
            stream.epoch = state["stream"]["epoch"]
    if conditioner is not None and state.get("conditioner"):
        _set_rng_state(conditioner, state["conditioner"]["rng"])
    # map_location moves every tensor in the file, including the RNG states, to the
    # training device; torch/cuda set_rng_state only accept CPU ByteTensors.
    torch.set_rng_state(state["torch_rng"].cpu())
    if state.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
    return state["epoch"], state["history"]
