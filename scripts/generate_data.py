#!/usr/bin/env python3
"""
scripts/generate_data.py

Generate training, validation, and test datasets for the drift experiment.

Usage:
    python scripts/generate_data.py --distance 5 --p_train 0.001
    python scripts/generate_data.py --all          # All distances in config
"""

import argparse
import yaml
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.utils.config import load_config, add_profile_arg

# Console output uses Unicode symbols (arrows, checkmarks). On Windows the
# default console codepage (cp1252) can't encode these, so force UTF-8.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from src.training.dataset import generate_and_save_splits, generate_test_splits
from src.circuits.surface_code import validate_circuit


def main():
    parser = argparse.ArgumentParser(description="Generate QEC syndrome datasets")
    parser.add_argument("--distance",   type=int,   default=None,    help="Code distance (3, 5, or 7)")
    parser.add_argument("--p_train",    type=float, default=0.001,   help="Training error rate")
    parser.add_argument("--n_train",    type=int,   default=None,    help="Training shots (default from config)")
    parser.add_argument("--n_val",      type=int,   default=None,    help="Validation shots (default from config)")
    parser.add_argument("--n_test",     type=int,   default=None,    help="Test shots per drift level")
    parser.add_argument("--config",     type=str,   default="configs/base_config.yaml")
    add_profile_arg(parser)
    parser.add_argument("--all",        action="store_true",          help="Generate for all distances in config")
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--only_test",  action="store_true",          help="Only (re)generate test sets; skip train/val")
    parser.add_argument("--force",      action="store_true",          help="Regenerate test sets even if they exist with the right size")
    args = parser.parse_args()

    cfg = load_config(args.config, args.profile)
    print(f"Config: {args.config} | profile: {cfg['_profile']}")

    n_train = args.n_train or cfg["data"]["n_train"]
    n_val   = args.n_val   or cfg["data"]["n_val"]
    n_test  = args.n_test  or cfg["data"]["n_test"]
    data_dir = cfg["data"]["data_dir"]
    p_eval_values = cfg["drift"]["p_eval_values"]

    distances = cfg["noise"]["code_distances"] if args.all else [args.distance or 5]

    for d in distances:
        print(f"\n{'='*60}")
        print(f"Distance d={d}")
        print(f"{'='*60}")

        # Validate circuit dimensions
        validate_circuit(d, args.p_train)

        # Training + validation splits
        if not args.only_test:
            generate_and_save_splits(
                distance=d,
                p_train=args.p_train,
                n_train=n_train,
                n_val=n_val,
                data_dir=data_dir,
                seed=args.seed,
            )

        # Test sets at each drift level
        generate_test_splits(
            distance=d,
            p_eval_values=p_eval_values,
            n_test=n_test,
            data_dir=data_dir,
            seed=args.seed + 99,
            force=args.force,
        )

    print("\nData generation complete.")


if __name__ == "__main__":
    main()
