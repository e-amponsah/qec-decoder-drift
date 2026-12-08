#!/usr/bin/env python3
"""
scripts/run_structured_sweep.py

Evaluate the trained (frozen) decoders on the structured drift
test sets from scripts/generate_drift_data.py.

Two classical references are always included:
    mwpm         frozen at the training model (what is deployed)
    mwpm_oracle  rebuilt from the TRUE drifted device at each level
                 (the top rung of the calibration ladder)

    python scripts/run_structured_sweep.py --distance 3 --drift d2_hotspot
    python scripts/run_structured_sweep.py --distance 3 --drift all --decoders gnn transformer

Output: results/curves/structured/d<d>_<drift>.csv with LER, Wilson CIs,
ratio vs frozen MWPM and vs oracle, and the drift size (KL, weight shift).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch

from src.utils.config import load_config, add_profile_arg
from src.circuits.noise_model import DRIFT_TYPES, make_drift_spec, drift_extra, build_both_bases
from src.decoders.mwpm_decoder import MWPMDecoder
from src.circuits.surface_code import get_detector_error_model
from src.evaluation.ler_estimator import estimate_combined_ler
from src.evaluation.sanity import is_constant_predictor, build_manifest, write_manifest
from src.training.dataset import load_dataset
from src.evaluation.checkpoints import load_trained_decoders
from scripts.generate_drift_data import drift_test_path, metrics_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance", type=int, default=3)
    ap.add_argument("--drift", nargs="+", default=["all"])
    ap.add_argument("--decoders", nargs="+", default=["gnn", "transformer"])
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--tag", type=str, default="",
                    help="checkpoint tag of the learned decoders (e.g. range, cond); outputs get the same suffix")
    ap.add_argument("--feature_source", choices=["train", "oracle"], default="train",
                    help="GNN edge features: training model (frozen use) or the true drifted device (oracle-informed; "
                         "meaningful for noise-conditioned models)")
    ap.add_argument("--config", type=str, default="configs/base_config.yaml")
    add_profile_arg(ap)
    args = ap.parse_args()

    cfg = load_config(args.config, args.profile)
    p_train, data_dir = cfg["noise"]["p_train"], cfg["data"]["data_dir"]
    out_dir = os.path.join(cfg["evaluation"]["results_dir"], "curves", "structured")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    d = args.distance
    drifts = sorted(DRIFT_TYPES) if args.drift == ["all"] else args.drift

    loaded = load_trained_decoders(d, p_train, cfg, device, tag=args.tag)
    sfx = f"_{args.tag}" if args.tag else ""
    if args.feature_source == "oracle":
        sfx += "_oraclefeats"
    decoders = {k: v for k, v in loaded.items() if k == "mwpm" or k in args.decoders}

    for drift in drifts:
        mpath = metrics_path(data_dir, d, drift)
        if not os.path.exists(mpath):
            print(f"[skip] {drift}: no data. Run scripts/generate_drift_data.py --distance {d} --drift {drift}")
            continue
        with open(mpath, encoding="utf-8") as f:
            metrics = json.load(f)
        param = DRIFT_TYPES[drift][1]
        print(f"\n== {drift} | d={d} | levels {[m['level'] for m in metrics.values()]}")

        rows, tests = [], []
        for m in sorted(metrics.values(), key=lambda m: m["level"]):
            level = m["level"]
            path = drift_test_path(data_dir, d, drift, level)
            if not os.path.exists(path):
                print(f"  [skip] missing {path}")
                continue
            tests.append(path)
            data = load_dataset(path)
            spec = make_drift_spec(drift, p_train, d, level, **m.get("extra", {}))
            cz, cx = build_both_bases(d, spec)
            oracle = MWPMDecoder.from_circuits(d, cz, cx)
            if args.feature_source == "oracle" and "gnn" in decoders:
                # true drifted edge probabilities on the trained graph (new D6 edges are dropped)
                decoders["gnn"].set_noise_model(get_detector_error_model(cz), get_detector_error_model(cx),
                                                keep_structure=True)
            print(f"  {param}={level:g}  KL={m['kl']:.3g}  shift={m['weight_shift']:.3f}")
            for name, dec in {**decoders, "mwpm_oracle": oracle}.items():
                r = dec.evaluate(data["syndromes_z"], data["observables_z"], data["syndromes_x"], data["observables_x"])
                st = estimate_combined_ler(r["n_errors_z"], r["n_errors_x"], data["num_shots"])
                const = any(r.get(k) is not None and is_constant_predictor(r[k]) for k in ("pred_one_frac_z", "pred_one_frac_x"))
                rows.append({"decoder": name, "distance": d, "p_train": p_train, "drift": drift, "param": param,
                             "level": level, "kl": m["kl"], "weight_shift": m["weight_shift"], "label": m["label"],
                             **{k: st[k] for k in ("ler_z", "ler_x", "ler_combined", "ci_lower_combined",
                                                   "ci_upper_combined", "reliable")},
                             "n_errors_z": r["n_errors_z"], "n_errors_x": r["n_errors_x"],
                             "n_shots": data["num_shots"], "constant_predictor": const})
                print(f"    [{name:12s}] LER={st['ler_combined']:.5f} "
                      f"[{st['ci_lower_combined']:.5f}, {st['ci_upper_combined']:.5f}]"
                      + ("" if st["reliable"] else " ⚠ low count") + (" ⚠ CONSTANT" if const else ""))

        df = pd.DataFrame(rows)
        if df.empty:
            continue
        ref = df[df.decoder == "mwpm"].set_index("level")["ler_combined"]
        orc = df[df.decoder == "mwpm_oracle"].set_index("level")["ler_combined"]
        df["ratio_vs_mwpm"] = df.ler_combined / df.level.map(ref)
        df["ratio_vs_oracle"] = df.ler_combined / df.level.map(orc)
        os.makedirs(out_dir, exist_ok=True)
        csv = os.path.join(out_dir, f"d{d}_{drift}{sfx}.csv")
        df.to_csv(csv, index=False)
        ckpts = [os.path.join(cfg["evaluation"]["results_dir"], "checkpoints", f"d{d}", f"{n}{('_' + args.tag) if args.tag else ''}_d{d}_best_{c}.pt")
                 for n in decoders if n != "mwpm" for c in ("z", "x")]
        write_manifest(build_manifest(ckpts, tests, cfg), os.path.join(out_dir, f"d{d}_{drift}{sfx}_manifest.json"))

        print(f"\n  LER / oracle ({drift}):")
        print(df.pivot(index="level", columns="decoder", values="ratio_vs_oracle").round(3).to_string())
        print(f"  saved → {csv}")


if __name__ == "__main__":
    main()
