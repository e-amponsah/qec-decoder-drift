#!/usr/bin/env python3
"""
scripts/run_recovery_curve.py

Recovery cost of the classical calibration ladder.

For each drift type and level: frozen MWPM, oracle MWPM, and adaptive MWPM
recalibrated from N calibration shots (detection events only), for several N,
prior strengths n0 and calibration repeats. Test shots are the 500k-shot sets
from scripts/generate_drift_data.py; calibration shots are sampled fresh from
the drifted device with separate seeds (nested: the N=1e3 set is the first
1e3 shots of the N=1e4 set, so curves are smooth in N).

    python scripts/run_recovery_curve.py --distance 3 --drift d2_hotspot d1_readout
    python scripts/run_recovery_curve.py --distance 3 --drift all --n_test 200000

Output (results/curves/recovery/):
    d<d>_<drift>.csv          one row per (level, N, n0, repeat)
    d<d>_recovery_cost.csv    shots to close 90% of the frozen-to-oracle gap (src/evaluation/recovery.py)
CPU only (PyMatching); no trained models needed.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.utils.config import load_config, add_profile_arg
from src.circuits.noise_model import DRIFT_TYPES, make_drift_spec, build_both_bases
from src.decoders.mwpm_decoder import MWPMDecoder
from src.decoders.adaptive_mwpm import AdaptiveMWPMDecoder
from src.evaluation.ler_estimator import estimate_combined_ler
from src.training.dataset import load_dataset
from scripts.generate_drift_data import drift_test_path, metrics_path


def evaluate(dec, data, n):
    r = dec.evaluate(data["syndromes_z"][:n], data["observables_z"][:n],
                     data["syndromes_x"][:n], data["observables_x"][:n])
    return estimate_combined_ler(r["n_errors_z"], r["n_errors_x"], n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance", type=int, default=3)
    ap.add_argument("--drift", nargs="+", default=["all"])
    ap.add_argument("--shots", nargs="+", type=float, default=[1e2, 1e3, 1e4, 1e5, 1e6],
                    help="calibration shots N")
    ap.add_argument("--n0", nargs="+", type=float, default=[1e3, 1e4], help="prior strengths (shots)")
    ap.add_argument("--repeats", type=int, default=3, help="independent calibration sets per point")
    ap.add_argument("--n_test", type=int, default=None, help="use only the first n_test test shots (faster)")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--config", type=str, default="configs/base_config.yaml")
    add_profile_arg(ap)
    args = ap.parse_args()

    cfg = load_config(args.config, args.profile)
    p_train, data_dir = cfg["noise"]["p_train"], cfg["data"]["data_dir"]
    out_dir = os.path.join(cfg["evaluation"]["results_dir"], "curves", "recovery")
    os.makedirs(out_dir, exist_ok=True)
    d = args.distance
    drifts = sorted(DRIFT_TYPES) if args.drift == ["all"] else args.drift
    shots = sorted(int(s) for s in args.shots)
    frozen = MWPMDecoder(d, p_train)
    adaptive = {n0: AdaptiveMWPMDecoder(d, p_train, n0=n0) for n0 in args.n0}

    for di, drift in enumerate(drifts):
        mpath = metrics_path(data_dir, d, drift)
        if not os.path.exists(mpath):
            print(f"[skip] {drift}: run scripts/generate_drift_data.py --distance {d} --drift {drift}")
            continue
        with open(mpath, encoding="utf-8") as f:
            metrics = json.load(f)
        rows = []
        for li, m in enumerate(sorted(metrics.values(), key=lambda m: m["level"])):
            path = drift_test_path(data_dir, d, drift, m["level"])
            if not os.path.exists(path):
                continue
            t0 = time.time()
            data = load_dataset(path)
            n = min(args.n_test or data["num_shots"], data["num_shots"])
            spec = make_drift_spec(drift, p_train, d, m["level"], **m.get("extra", {}))
            cz, cx = build_both_bases(d, spec)
            oracle = MWPMDecoder.from_circuits(d, cz, cx)
            ref = {"frozen": evaluate(frozen, data, n), "oracle": evaluate(oracle, data, n)}
            base = {"drift": drift, "distance": d, "level": m["level"], "param": m["param"], "kl": m["kl"],
                    "weight_shift": m["weight_shift"], "n_test": n,
                    "ler_frozen": ref["frozen"]["ler_combined"], "ler_oracle": ref["oracle"]["ler_combined"]}
            for rep in range(args.repeats):
                seed = args.seed + 100_000 * di + 1000 * li + 10 * rep
                calz = cz.compile_detector_sampler(seed=seed).sample(shots[-1])
                calx = cx.compile_detector_sampler(seed=seed + 1).sample(shots[-1])
                for N in shots:
                    for n0, dec in adaptive.items():
                        st = evaluate(dec.calibrate(calz[:N], calx[:N]), data, n)
                        rows.append({**base, "N": N, "n0": n0, "repeat": rep,
                                     "ler_adaptive": st["ler_combined"],
                                     "ci_lower": st["ci_lower_combined"], "ci_upper": st["ci_upper_combined"]})
            print(f"  {drift} {m['param']}={m['level']:g}: frozen/oracle "
                  f"{ref['frozen']['ler_combined'] / ref['oracle']['ler_combined']:.3f} ({time.time() - t0:.0f}s)")
        df = pd.DataFrame(rows)
        if df.empty:
            continue
        df["ratio_vs_oracle"] = df.ler_adaptive / df.ler_oracle
        df["frozen_vs_oracle"] = df.ler_frozen / df.ler_oracle
        df.to_csv(os.path.join(out_dir, f"d{d}_{drift}.csv"), index=False)

        med = df.groupby(["level", "n0", "N"]).ratio_vs_oracle.median().reset_index()
        for n0 in args.n0:
            print(f"\n  {drift} | median adaptive LER / oracle | n0={n0:g}")
            tab = med[med.n0 == n0].pivot(index="level", columns="N", values="ratio_vs_oracle")
            tab.insert(0, "frozen", df.groupby("level").frozen_vs_oracle.first())
            print(tab.round(3).to_string())
    files = [os.path.join(out_dir, f"d{d}_{dr}.csv") for dr in drifts]
    files = [f for f in files if os.path.exists(f)]
    if files:
        from src.evaluation.recovery import add_ceiling, recovery_cost
        cost = recovery_cost(add_ceiling(pd.concat([pd.read_csv(f) for f in files], ignore_index=True)), frac=0.9)
        path = os.path.join(out_dir, f"d{d}_recovery_cost.csv")
        cost.to_csv(path, index=False)
        print(f"\nrecovery cost (shots to close 90% of the frozen-to-oracle gap) → {path}")
        print(cost[cost.needs_recalibration][["drift", "level", "n0", "frozen_vs_oracle", "shots_to_90pct",
                                              "censored", "harm"]].round(3).to_string(index=False))

if __name__ == "__main__":
    main()
