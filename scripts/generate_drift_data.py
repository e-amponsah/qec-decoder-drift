#!/usr/bin/env python3
"""
scripts/generate_drift_data.py

Test sets for the structured drift types D0-D6.

For each drift type and level, samples n_test shots from the drifted device
(src/circuits/noise_model.py) and records both drift-size measures
(KL divergence and matching-weight shift vs the training device).

    python scripts/generate_drift_data.py --distance 3 --drift d2_hotspot
    python scripts/generate_drift_data.py --distance 3 --drift all --profile local_4gb
    python scripts/generate_drift_data.py --distance 3 --drift d2_hotspot --levels 1 5 20 --k 2

Output:
    data/raw/drift/<drift>/d<d>_<drift>_<level>_test.npz
    data/raw/drift/<drift>/d<d>_<drift>_metrics.json   (level -> kl, weight_shift, label)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.config import load_config, add_profile_arg
from src.circuits.noise_model import DRIFT_TYPES, make_drift_spec, drift_levels, drift_extra, drift_metrics
from src.training.dataset import generate_dataset_from_spec, save_dataset


def level_tag(v: float) -> str:
    return f"{v:g}".replace(".", "p")


def drift_test_path(data_dir: str, distance: int, drift: str, level: float) -> str:
    return os.path.join(data_dir, "raw", "drift", drift, f"d{distance}_{drift}_{level_tag(level)}_test.npz")


def metrics_path(data_dir: str, distance: int, drift: str) -> str:
    return os.path.join(data_dir, "raw", "drift", drift, f"d{distance}_{drift}_metrics.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance", type=int, default=3)
    ap.add_argument("--drift", nargs="+", default=["all"], help=f"drift types or 'all': {sorted(DRIFT_TYPES)}")
    ap.add_argument("--levels", nargs="+", type=float, default=None, help="override levels (one drift type only)")
    ap.add_argument("--n_test", type=int, default=None, help="shots per level (default: config data.n_test)")
    ap.add_argument("--k", type=int, default=None, help="d2_hotspot: number of hot qubits")
    ap.add_argument("--mode", type=str, default=None, help="d5_intra_run: linear | step")
    ap.add_argument("--n_pairs", type=int, default=None, help="d6_correlated: number of pairs")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--force", action="store_true", help="regenerate existing files")
    ap.add_argument("--config", type=str, default="configs/base_config.yaml")
    add_profile_arg(ap)
    args = ap.parse_args()

    cfg = load_config(args.config, args.profile)
    p_train = cfg["noise"]["p_train"]
    data_dir = cfg["data"]["data_dir"]
    n_test = args.n_test or cfg["data"]["n_test"]
    drifts = sorted(DRIFT_TYPES) if args.drift == ["all"] else args.drift
    if args.levels and len(drifts) > 1:
        ap.error("--levels can only be used with a single drift type")

    for di, drift in enumerate(drifts):
        extra = drift_extra(drift, cfg)
        for (name, key), flag in {("d2_hotspot", "k"): args.k, ("d5_intra_run", "mode"): args.mode,
                                  ("d6_correlated", "n_pairs"): args.n_pairs}.items():
            if drift == name and flag is not None:
                extra[key] = flag
        levels = args.levels or drift_levels(drift, cfg)
        param = DRIFT_TYPES[drift][1]
        print(f"\n== {drift} | d={args.distance} | {param} in {levels} | {n_test:,} shots/level | extra={extra}")

        mpath = metrics_path(data_dir, args.distance, drift)
        metrics = {}
        if os.path.exists(mpath):
            with open(mpath, encoding="utf-8") as f:
                metrics = json.load(f)

        for li, level in enumerate(levels):
            spec = make_drift_spec(drift, p_train, args.distance, level, **extra)
            m = drift_metrics(args.distance, p_train, spec)
            metrics[f"{level:g}"] = {"level": level, "param": param, "label": spec.label, "extra": extra, **m}
            path = drift_test_path(data_dir, args.distance, drift, level)
            print(f"  {param}={level:<8g} KL={m['kl']:.4g}  weight_shift={m['weight_shift']:.3f}  ({spec.label})")
            if os.path.exists(path) and not args.force:
                print(f"    exists, skipping (use --force) → {path}")
                continue
            seed = args.seed + 1000 * di + 10 * li
            save_dataset(generate_dataset_from_spec(args.distance, spec, n_test, seed=seed), path)

        os.makedirs(os.path.dirname(mpath), exist_ok=True)
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"  metrics → {mpath}")


if __name__ == "__main__":
    main()
