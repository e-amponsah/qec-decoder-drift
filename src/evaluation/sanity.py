"""
src/evaluation/sanity.py

Guards that stop stale or broken results from reaching a figure.

  * is_constant_predictor  -- a decoder that always outputs 0 or always 1
  * build_manifest         -- record exactly which checkpoints / test files a
                              sweep used (size, mtime, shot counts, git commit)
  * check_manifest         -- refuse to plot if any of those have since changed
  * check_test_sizes       -- refuse to run a sweep on undersized test sets
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from typing import Dict, Iterable, List

import numpy as np


# ─── Constant predictor ─────────────────────────────────────────────────────

def is_constant_predictor(pred_one_frac: float, tol: float = 1e-4) -> bool:
    """True if (almost) every prediction is the same class."""
    return pred_one_frac <= tol or pred_one_frac >= 1.0 - tol


# ─── Test-set size check ────────────────────────────────────────────────────

def npz_num_shots(path: str) -> int:
    with np.load(path) as data:
        return int(data["num_shots"])


def check_test_sizes(test_paths: Dict[float, str], expected_shots: int,
                     allow_small: bool = False) -> List[str]:
    """
    Return a list of problems (empty if fine). Raises unless allow_small.
    """
    problems = []
    for p, path in sorted(test_paths.items()):
        n = npz_num_shots(path)
        if n < expected_shots:
            problems.append(f"p_eval={p:.4f}: {n:,} shots < expected {expected_shots:,} ({path})")
    if problems and not allow_small:
        raise RuntimeError(
            "Undersized test sets (regenerate with "
            "`python scripts/generate_data.py --distance D --only_test`, "
            "or pass --allow_small_test for a dry run):\n  " + "\n  ".join(problems))
    return problems


# ─── Provenance manifest ────────────────────────────────────────────────────

def _file_record(path: str) -> dict:
    st = os.stat(path)
    return {"path": path.replace("\\", "/"), "size": st.st_size, "mtime": st.st_mtime}


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=5)
        commit = out.stdout.strip() or "unknown"
        return commit + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def build_manifest(checkpoints: Iterable[str], test_files: Iterable[str], cfg: dict) -> dict:
    tests = []
    for t in test_files:
        rec = _file_record(t)
        rec["num_shots"] = npz_num_shots(t)
        tests.append(rec)
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "config_hash": config_hash(cfg),
        "checkpoints": [_file_record(c) for c in checkpoints if os.path.exists(c)],
        "test_files": tests,
    }


def write_manifest(manifest: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def check_manifest(path: str) -> List[str]:
    """
    Compare a saved manifest with the files on disk now. Returns a list of
    problems (empty = results are still current).
    """
    if not os.path.exists(path):
        return [f"No sweep manifest at {path}: results predate provenance tracking; rerun the sweep."]
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    problems = []
    for rec in m.get("checkpoints", []) + m.get("test_files", []):
        p = rec["path"]
        if not os.path.exists(p):
            problems.append(f"missing now: {p}")
            continue
        st = os.stat(p)
        if st.st_size != rec["size"] or abs(st.st_mtime - rec["mtime"]) > 1.0:
            problems.append(f"changed since the sweep: {p}")
    return problems
