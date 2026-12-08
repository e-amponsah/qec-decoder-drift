#!/usr/bin/env python3
"""
scripts/diagnose_gnn_vs_matching.py

Where does the GNN lose to (correlated) matching? Shot-by-shot comparison of a
trained GNN with frozen MWPM and correlated MWPM on one test set, to decide
where its errors come from (used at d = 5).

For every shot and basis it records which decoders are right, and features of
the syndrome:
    n_events     number of detection events
    t_span       rounds spanned by the events (max t - min t)
    s_span       spatial extent of the events (max of x-range, y-range, in lattice units)
    gnn_conf     |GNN logit| (confidence)

Readouts:
  * outcome table: both right / GNN-only wrong / matching-only wrong / both wrong
  * LER of each decoder per n_events and per t_span bin, and the GNN/corr ratio
  * "receptive field" test: GNN-vs-corr ratio for shots whose events span more
    rounds than the GNN has message-passing layers, vs fewer. If the GNN's excess
    errors concentrate where t_span > layers, depth is the bottleneck; if the ratio
    is flat across bins, the model is data/capacity-limited instead.
  * confidence of GNN-only errors vs correct GNN calls

    python scripts/diagnose_gnn_vs_matching.py --distance 5 --n_shots 200000 --profile gpu_16gb
    python scripts/diagnose_gnn_vs_matching.py --distance 3 --tag cond

Output: results/<model>/diagnostics/gnn_vs_matching_d<d>[_tag].{csv,json} (per-bin tables + summary)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch

from src.utils.config import load_config, add_profile_arg
from src.circuits.surface_code import build_both_basis_circuits, get_detector_coordinates
from src.decoders.mwpm_decoder import MWPMDecoder
from src.training.dataset import load_dataset
from src.evaluation.checkpoints import load_trained_decoders


def syndrome_features(dets: np.ndarray, coords: np.ndarray) -> pd.DataFrame:
    """n_events, t_span, s_span per shot (vectorised with masked min/max)."""
    d = dets.astype(bool)
    n = d.sum(1)
    big = 1e9
    out = {"n_events": n}
    for name, cols in (("t", [2]), ("x", [0]), ("y", [1])):
        c = coords[:, cols[0]][None, :]
        hi = np.where(d, c, -big).max(1)
        lo = np.where(d, c, big).min(1)
        out[f"{name}_span"] = np.where(n > 0, hi - lo, 0.0)
    df = pd.DataFrame(out)
    # Stim's surface-code coordinates put neighbouring qubits 1 unit apart (data and
    # measure qubits interleaved), so 2 units = one lattice step
    df["s_span"] = np.maximum(df.x_span, df.y_span) / 2.0
    return df.drop(columns=["x_span", "y_span"])


def ler_table(df: pd.DataFrame, by: str, bins) -> pd.DataFrame:
    g = df.groupby(pd.cut(df[by], bins, right=False), observed=True)
    t = g.agg(shots=("truth", "size"), gnn=("gnn_wrong", "mean"), mwpm=("mwpm_wrong", "mean"),
              corr=("corr_wrong", "mean"), gnn_only=("gnn_only", "sum"), corr_only=("corr_only", "sum"))
    t["gnn_over_corr"] = t["gnn"] / t["corr"].replace(0, np.nan)
    t["gnn_over_mwpm"] = t["gnn"] / t["mwpm"].replace(0, np.nan)
    t.index = t.index.astype(str)
    return t.reset_index().rename(columns={by: f"{by}_bin"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance", type=int, default=5)
    ap.add_argument("--p_eval", type=float, default=None, help="test set noise level (default: p_train)")
    ap.add_argument("--n_shots", type=int, default=200_000, help="test shots per basis to analyse")
    ap.add_argument("--tag", type=str, default="", help="GNN checkpoint tag (e.g. range, cond)")
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--config", type=str, default="configs/base_config.yaml")
    add_profile_arg(ap)
    args = ap.parse_args()

    cfg = load_config(args.config, args.profile)
    p_train = cfg["noise"]["p_train"]
    p_eval = args.p_eval or p_train
    d = args.distance
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = os.path.join(cfg["data"]["data_dir"], "raw", f"d{d}_p{p_eval:.4f}_test.npz")
    data = load_dataset(path)
    n = min(args.n_shots, data["num_shots"])
    print(f"d={d} p_eval={p_eval:g} | {n:,} shots per basis from {path} | device={device}")

    gnn = load_trained_decoders(d, p_train, cfg, device, tag=args.tag).get("gnn")
    if gnn is None:
        sys.exit(f"no GNN checkpoint for d={d} tag={args.tag!r} in {cfg['evaluation']['results_dir']}checkpoints/d{d}/")
    layers = getattr(gnn, "meta", {}).get("num_layers", cfg["gnn"]["num_layers"])
    mwpm = MWPMDecoder(d, p_train)
    corr = MWPMDecoder(d, p_train, correlated=True)
    cz, cx = build_both_basis_circuits(d, p_train)

    frames = []
    t0 = time.time()
    logits = gnn.predict_logits_batch(data["syndromes_z"][:n], data["syndromes_x"][:n], batch_size=args.batch_size)
    print(f"  GNN inference: {time.time() - t0:.0f}s")
    for b, circ, lg in (("z", cz, logits[0]), ("x", cx, logits[1])):
        dets = data[f"syndromes_{b}"][:n]
        truth = data[f"observables_{b}"][:n, 0].astype(int)
        pm = mwpm.matcher_z if b == "z" else mwpm.matcher_x
        pc = corr.matcher_z if b == "z" else corr.matcher_x
        p_m = pm.decode_batch(dets)[:, 0].astype(int)
        p_c = pc.decode_batch(dets, enable_correlations=True)[:, 0].astype(int)
        p_g = (np.asarray(lg).reshape(-1) > gnn_threshold(gnn)).astype(int)
        f = syndrome_features(dets, get_detector_coordinates(circ))
        f["basis"], f["truth"] = b, truth
        f["gnn_wrong"], f["mwpm_wrong"], f["corr_wrong"] = p_g != truth, p_m != truth, p_c != truth
        f["gnn_conf"] = np.abs(np.asarray(lg).reshape(-1))
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["gnn_only"] = df.gnn_wrong & ~df.corr_wrong
    df["corr_only"] = df.corr_wrong & ~df.gnn_wrong

    rounds = int(df.t_span.max()) + 1
    out_dir = os.path.join(cfg["evaluation"]["results_dir"], "diagnostics")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"gnn_vs_matching_d{d}{('_' + args.tag) if args.tag else ''}")

    ev_bins = [0, 1, 2, 4, 6, 8, 12, 16, 24, 32, 1e9]
    t_bins = sorted(set([0, 1, 2, 4, layers, layers + 1, 2 * layers, 1e9]))
    by_n = ler_table(df, "n_events", ev_bins)
    by_t = ler_table(df, "t_span", t_bins)
    rf = {}
    for name, m in (("t_span<=layers", df.t_span <= layers), ("t_span>layers", df.t_span > layers)):
        s = df[m]
        rf[name] = {"shots": int(len(s)), "share_of_gnn_only_errors": float(s.gnn_only.sum() / max(1, df.gnn_only.sum())),
                    "gnn_ler": float(s.gnn_wrong.mean()), "corr_ler": float(s.corr_wrong.mean()),
                    "gnn_over_corr": float(s.gnn_wrong.mean() / max(1e-12, s.corr_wrong.mean()))}
    outcome = {
        "both_right": int((~df.gnn_wrong & ~df.corr_wrong).sum()),
        "gnn_only_wrong": int(df.gnn_only.sum()),
        "corr_only_wrong": int(df.corr_only.sum()),
        "both_wrong": int((df.gnn_wrong & df.corr_wrong).sum()),
    }
    conf = {
        "median_conf_gnn_correct": float(df.gnn_conf[~df.gnn_wrong].median()),
        "median_conf_gnn_only_errors": float(df.gnn_conf[df.gnn_only].median()),
        "share_gnn_only_errors_low_conf(<1)": float((df.gnn_conf[df.gnn_only] < 1).mean()),
    }
    lers = {k: float(1 - (1 - df[df.basis == "z"][k].mean()) * (1 - df[df.basis == "x"][k].mean()))
            for k in ("gnn_wrong", "mwpm_wrong", "corr_wrong")}
    summary = {"distance": d, "p_eval": p_eval, "tag": args.tag, "n_shots_per_basis": n, "gnn_layers": layers,
               "rounds": rounds, "ler_combined": {"gnn": lers["gnn_wrong"], "mwpm": lers["mwpm_wrong"],
                                                  "corr_mwpm": lers["corr_wrong"]},
               "outcomes": outcome, "receptive_field": rf, "confidence": conf}

    by_n.assign(table="by_n_events").to_csv(stem + "_by_events.csv", index=False)
    by_t.assign(table="by_t_span").to_csv(stem + "_by_tspan.csv", index=False)
    with open(stem + ".json", "w") as fh:
        json.dump(summary, fh, indent=2)

    pd.set_option("display.width", 160)
    print(f"\nCombined LER: GNN {lers['gnn_wrong']:.5f} | MWPM {lers['mwpm_wrong']:.5f} | correlated MWPM {lers['corr_wrong']:.5f}")
    print(f"Outcomes (both bases): {outcome}")
    print(f"\nBy number of detection events:\n{by_n.round(5).to_string(index=False)}")
    print(f"\nBy rounds spanned (GNN has {layers} message-passing layers, circuit has {rounds} rounds):\n"
          f"{by_t.round(5).to_string(index=False)}")
    print(f"\nReceptive-field test: {json.dumps(rf, indent=1)}")
    print(f"Confidence: {conf}")
    print(f"\nsaved → {stem}.json, {stem}_by_events.csv, {stem}_by_tspan.csv")


def gnn_threshold(gnn) -> float:
    """Decision threshold on the logit (0 unless the decoder carries a tuned one)."""
    t = getattr(gnn, "logit_threshold", 0.0)
    return float(t) if t is not None else 0.0


if __name__ == "__main__":
    main()
