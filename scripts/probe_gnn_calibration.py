#!/usr/bin/env python3
"""
scripts/probe_gnn_calibration.py

Can a frozen GNN use calibration information WITHOUT
retraining? The GNN reads each edge's error probability as an input feature,
so we rebuild its input graph and keep its weights:

    gnn_frozen        training-model features (deployed)
    gnn_adaptive      edge probabilities re-estimated from N calibration shots
                      (same estimator and prior as AdaptiveMWPMDecoder)
    gnn_oracle_feats  TRUE drifted edge probabilities on the trained graph

Classical references at the same levels: frozen MWPM, adaptive MWPM (same N),
oracle MWPM. A GNN trained at one noise point may have learned to ignore the
probability feature; this probe measures whether it did (the noise-conditioned
GNN is the fix if so).

    python scripts/probe_gnn_calibration.py --distance 3 --drift d2_hotspot d1_readout --n_test 200000
    python scripts/probe_gnn_calibration.py --distance 3 --tag cond        # noise-conditioned GNN

Output: results/curves/calibration_probe/d<d>_<drift>[_<tag>][_<suffix>].csv  (tag in the name, so probes of
different models do not overwrite each other)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch

from src.utils.config import load_config, add_profile_arg
from src.circuits.noise_model import DRIFT_TYPES, NoiseSpec, make_drift_spec, build_both_bases
from src.circuits.surface_code import get_detector_error_model
from src.decoders.mwpm_decoder import MWPMDecoder
from src.decoders.adaptive_mwpm import AdaptiveMWPMDecoder
from src.evaluation.ler_estimator import estimate_combined_ler
from src.training.dataset import load_dataset
from src.evaluation.checkpoints import load_trained_decoders
from scripts.generate_drift_data import drift_test_path, metrics_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance", type=int, default=3)
    ap.add_argument("--drift", nargs="+", default=["d1_readout", "d2_hotspot", "d0_global", "d6_correlated"])
    ap.add_argument("--shots", nargs="+", type=float, default=[1e3, 1e5], help="calibration shots N")
    ap.add_argument("--n0", type=float, default=1e3)
    ap.add_argument("--n_test", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--tag", type=str, default="", help="GNN checkpoint tag, e.g. 'cond' for the noise-conditioned GNN")
    ap.add_argument("--config", type=str, default="configs/base_config.yaml")
    ap.add_argument("--suffix", type=str, default="", help="extra text for the output file name, so a new run never overwrites an earlier probe (e.g. curve)")
    add_profile_arg(ap)
    args = ap.parse_args()

    cfg = load_config(args.config, args.profile)
    p_train, data_dir = cfg["noise"]["p_train"], cfg["data"]["data_dir"]
    out_dir = os.path.join(cfg["evaluation"]["results_dir"], "curves", "calibration_probe")
    os.makedirs(out_dir, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    d = args.distance
    shots = sorted(int(s) for s in args.shots)

    gnn = load_trained_decoders(d, p_train, cfg, device, tag=args.tag)["gnn"]
    print(f"GNN{(' [' + args.tag + ']') if args.tag else ''}: edge feature={gnn.prob_feature} "
          f"conditioned={getattr(gnn, 'meta', {}).get('conditioned', False)}")
    frozen = MWPMDecoder(d, p_train)
    tz, tx = build_both_bases(d, NoiseSpec(p=p_train))
    train_dems = (get_detector_error_model(tz), get_detector_error_model(tx))

    for di, drift in enumerate(args.drift):
        mpath = metrics_path(data_dir, d, drift)
        if not os.path.exists(mpath):
            print(f"[skip] {drift}: no data")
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
            n = min(args.n_test, data["num_shots"])
            test = (data["syndromes_z"][:n], data["observables_z"][:n], data["syndromes_x"][:n], data["observables_x"][:n])
            spec = make_drift_spec(drift, p_train, d, m["level"], **m.get("extra", {}))
            cz, cx = build_both_bases(d, spec)
            base = {"drift": drift, "distance": d, "level": m["level"], "param": m["param"],
                    "kl": m["kl"], "weight_shift": m["weight_shift"], "n_test": n}

            def record(name, dec, N=0):
                r = dec.evaluate(*test)
                st = estimate_combined_ler(r["n_errors_z"], r["n_errors_x"], n)
                rows.append({**base, "decoder": name, "N": N, "ler": st["ler_combined"],
                             "ci_lower": st["ci_lower_combined"], "ci_upper": st["ci_upper_combined"]})

            record("mwpm_frozen", frozen)
            record("mwpm_oracle", MWPMDecoder.from_circuits(d, cz, cx))
            gnn.set_noise_model(*train_dems)
            record("gnn_frozen", gnn)
            seed = args.seed + 10_000 * di + 100 * li
            calz = cz.compile_detector_sampler(seed=seed).sample(shots[-1])
            calx = cx.compile_detector_sampler(seed=seed + 1).sample(shots[-1])
            for N in shots:
                ad = AdaptiveMWPMDecoder(d, p_train, n0=args.n0).calibrate(calz[:N], calx[:N])
                record("mwpm_adaptive", ad, N)
                gnn.set_noise_model(*train_dems)
                gnn.set_edge_probs(ad.edge_prob_dict("z"), ad.edge_prob_dict("x"))
                record("gnn_adaptive", gnn, N)
            # true drifted probabilities on the trained graph structure (what a
            # conditioned model was trained on; new D6 edges are dropped)
            gnn.set_noise_model(get_detector_error_model(cz), get_detector_error_model(cx), keep_structure=True)
            record("gnn_oracle_feats", gnn)
            gnn.set_noise_model(*train_dems)
            print(f"  {drift} {m['param']}={m['level']:g} done ({time.time() - t0:.0f}s)")

        df = pd.DataFrame(rows)
        if df.empty:
            continue
        orc = df[df.decoder == "mwpm_oracle"].set_index("level")["ler"]
        df["ratio_vs_oracle"] = df.ler / df.level.map(orc)
        df.to_csv(os.path.join(out_dir, f"d{d}_{drift}{('_' + args.tag) if args.tag else ''}{('_' + args.suffix) if args.suffix else ''}.csv"), index=False)
        df["col"] = df.decoder + df.N.map(lambda N: f"@{N:g}" if N else "")
        print(f"\n  {drift} | LER / oracle MWPM")
        print(df.pivot(index="level", columns="col", values="ratio_vs_oracle").round(3).to_string())


if __name__ == "__main__":
    main()
