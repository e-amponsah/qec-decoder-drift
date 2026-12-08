"""
src/utils/config.py

Config loading with hardware profiles.

    cfg = load_config("configs/base_config.yaml", profile="colab_pro")

The base config holds every experiment setting. A profile
(configs/profiles/<name>.yaml) overrides only hardware-dependent values
(batch sizes, workers, shot counts, distances), deep-merged on top. The same
code then runs on the local 4 GB GPU, Colab Pro, or a cluster with no edits.
"""

from __future__ import annotations

import copy
import os
from typing import Optional

import yaml

PROFILE_DIR = os.path.join("configs", "profiles")


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base` (override wins)."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def available_profiles() -> list:
    if not os.path.isdir(PROFILE_DIR):
        return []
    return sorted(f[:-5] for f in os.listdir(PROFILE_DIR) if f.endswith(".yaml"))


def load_config(path: str = "configs/base_config.yaml", profile: Optional[str] = None) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    profile = profile or os.environ.get("QEC_PROFILE")
    if profile:
        ppath = profile if profile.endswith(".yaml") else os.path.join(PROFILE_DIR, f"{profile}.yaml")
        if not os.path.exists(ppath):
            raise FileNotFoundError(f"Profile '{profile}' not found. Available: {available_profiles()}")
        with open(ppath, encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    cfg["_profile"] = profile or "base"
    # Project-wide noise model (uniform | si1000): every circuit built after this follows it.
    from src.circuits.noise_model import set_default_noise_model
    set_default_noise_model(cfg.get("noise", {}).get("model", "uniform"))
    return cfg


def add_profile_arg(parser) -> None:
    parser.add_argument(
        "--profile", type=str, default=None,
        help=f"Hardware profile from configs/profiles/ (e.g. local_4gb, colab_pro, cluster). "
             f"Default: $QEC_PROFILE or none (base config only).",
    )


def apply_overrides(cfg: dict, overrides) -> dict:
    """Apply command-line overrides 'a.b.c=value' (value parsed as YAML), in place.

        apply_overrides(cfg, ["gnn.max_epochs=60", "training.stream.shots_per_epoch=4000000"])
    """
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key.path=value, got {item!r}")
        key, raw = item.split("=", 1)
        node = cfg
        parts = key.strip().split(".")
        for k in parts[:-1]:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise ValueError(f"cannot set {key}: {k} is not a section")
        node[parts[-1]] = yaml.safe_load(raw)
    from src.circuits.noise_model import set_default_noise_model
    set_default_noise_model(cfg.get("noise", {}).get("model", "uniform"))
    cfg.setdefault("_overrides", []).extend(overrides or [])
    return cfg
