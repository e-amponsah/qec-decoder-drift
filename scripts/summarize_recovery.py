#!/usr/bin/env python3
"""
scripts/summarize_recovery.py

Recompute the recovery-cost table from existing recovery-curve CSVs (no
decoding): ceiling reference and shots needed to close 90% of the gap.
See src/evaluation/recovery.py.

    python scripts/summarize_recovery.py --distance 3
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from src.utils.config import load_config, add_profile_arg
from src.evaluation.recovery import add_ceiling, recovery_cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance", type=int, default=3)
    ap.add_argument("--frac", type=float, default=0.9, help="fraction of the frozen-to-ceiling gap to close")
    ap.add_argument("--min_gap", type=float, default=0.05, help="frozen must be this much worse than the reference")
    ap.add_argument("--ref", choices=["oracle", "ceiling"], default="oracle",
                    help="gap reference: oracle (drift recovery, default) or ceiling (incl. decomposition bonus)")
    ap.add_argument("--config", type=str, default="configs/base_config.yaml")
    add_profile_arg(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.profile)
    rdir = os.path.join(cfg["evaluation"]["results_dir"], "curves", "recovery")
    files = [f for f in sorted(glob.glob(os.path.join(rdir, f"d{args.distance}_*.csv"))) if "recovery_cost" not in f]
    if not files:
        sys.exit(f"no recovery curves in {rdir}; run scripts/run_recovery_curve.py first")
    df = add_ceiling(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
    cost = recovery_cost(df, frac=args.frac, min_gap=args.min_gap, ref=args.ref)
    path = os.path.join(rdir, f"d{args.distance}_recovery_cost.csv")
    cost.to_csv(path, index=False)
    col = f"shots_to_{int(args.frac * 100)}pct"
    show = cost[cost.needs_recalibration][["drift", "level", "n0", "frozen_vs_oracle", "oracle_vs_ceiling",
                                           col, "censored", "gap_closed_at_max_N", "harm"]]
    pd.set_option("display.width", 160)
    print(f"{col} = shots to close {args.frac:.0%} of the frozen-to-{args.ref} gap; "
          f"oracle_vs_ceiling = decomposition bonus (ceiling = min(oracle, best adaptive at N_max))")
    print(show.round(3).to_string(index=False))
    print(f"\nno-drift harm of recalibrating (max over N of adaptive/frozen - 1), by n0:")
    base = cost.sort_values("kl").groupby(["drift", "n0"]).harm.first().unstack()
    print(base.round(3).to_string())
    print(f"\nsaved → {path}")


if __name__ == "__main__":
    main()
