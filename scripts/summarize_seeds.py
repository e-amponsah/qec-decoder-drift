#!/usr/bin/env python3
"""
scripts/summarize_seeds.py

Seed statistics for the structured-drift sweeps: for every model, drift type and level, the mean,
standard deviation, min and max over seeds of LER / oracle MWPM (and LER / frozen MWPM), read only
from the sweep CSVs written by scripts/run_structured_sweep.py.

Models and their files (d<d>_<drift>_<tag>.csv in <results_dir>/curves/structured/):
  fixed            fixed_s1..s3        (single noise level, streamed training)
  range            range_s1..s3        (+ the original "range" run as seed 0 unless --no_original)
  cond             cond_s1..s3         (+ "cond")
  cond_oraclefeats cond_s<k>_oraclefeats (+ "cond_oraclefeats")
  frozen_dataset   the original frozen GNN (untagged file; stored finite dataset, one run)
  tfm_fixed/range  transformer, tfm_fixed_s1..s3 / tfm_range_s1..s3 (architecture check)
  frozen_mwpm      MWPM with the training-point noise model (deterministic; mean over the files)

Outputs <results_dir>/curves/structured/d<d>_seeds_summary.csv (one row per model x drift x level,
with the per-seed values and the files they came from) and prints the mean +- sd tables.

    python scripts/summarize_seeds.py --distance 3 --profile gpu_16gb
    python scripts/summarize_seeds.py --distance 3 --results_dir results/si1000      # local copy
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DRIFTS = ["d0_global", "d1_readout", "d2_hotspot", "d3_bias", "d4_gradient", "d5_intra_run", "d6_correlated"]
SEEDED = {  # model -> (seed tag template, original tag or None)
    "fixed": ("fixed_s{k}", None),
    "range": ("range_s{k}", "range"),
    "cond": ("cond_s{k}", "cond"),
    "cond_oraclefeats": ("cond_s{k}_oraclefeats", "cond_oraclefeats"),
    "tfm_fixed": ("tfm_fixed_s{k}", None),      # transformer, single noise level (architecture check)
    "tfm_range": ("tfm_range_s{k}", None),      # transformer, noise-range training
}
ORDER = ["frozen_mwpm", "frozen_dataset", "fixed", "range", "cond", "cond_oraclefeats", "tfm_fixed", "tfm_range"]


def read_sweep(path):
    """level -> dict(shift, gnn, mwpm, mwpm_oracle) LER (combined over bases). The learned decoder's LER is
    stored under "gnn" whether the sweep evaluated a GNN or a transformer (one learned model per file)."""
    df = pd.read_csv(path)
    p = df.pivot_table(index="level", columns="decoder", values="ler_combined")
    learned = "gnn" if "gnn" in p.columns else ("transformer" if "transformer" in p.columns else None)
    shift = df.groupby("level").weight_shift.first()
    out = {}
    for lv, r in p.iterrows():
        v = dict(shift=float(shift[lv]), **{k: float(r[k]) for k in ("mwpm", "mwpm_oracle") if k in r})
        if learned:
            v["gnn"] = float(r[learned])
        out[lv] = v
    return out


def collect(sdir, d, seeds, use_original):
    rows = []
    for drift in DRIFTS:
        files = {}
        for model, (tmpl, orig) in SEEDED.items():
            tags = ([orig] if (use_original and orig) else []) + [tmpl.format(k=k) for k in seeds]
            files[model] = [(t, os.path.join(sdir, f"d{d}_{drift}_{t}.csv")) for t in tags]
        files["frozen_dataset"] = [("frozen", os.path.join(sdir, f"d{d}_{drift}.csv"))]
        mwpm = {}
        for model, lst in files.items():
            per_level = {}
            for tag, path in lst:
                if not os.path.exists(path):
                    continue
                for lv, v in read_sweep(path).items():
                    if "gnn" not in v:
                        continue
                    per_level.setdefault(lv, []).append((tag, path, v))
                    mwpm.setdefault(lv, []).append((v["shift"], v["mwpm"] / v["mwpm_oracle"], path))
            for lv, items in per_level.items():
                r_or = np.array([v["gnn"] / v["mwpm_oracle"] for _, _, v in items])
                r_fr = np.array([v["gnn"] / v["mwpm"] for _, _, v in items])
                rows.append(dict(drift=drift, level=lv, shift=items[0][2]["shift"], model=model, n=len(items),
                                 vs_oracle_mean=r_or.mean(), vs_oracle_sd=r_or.std(ddof=1) if len(r_or) > 1 else np.nan,
                                 vs_oracle_min=r_or.min(), vs_oracle_max=r_or.max(),
                                 vs_frozen_mwpm_mean=r_fr.mean(),
                                 vs_frozen_mwpm_sd=r_fr.std(ddof=1) if len(r_fr) > 1 else np.nan,
                                 per_seed=";".join(f"{t}={x:.4f}" for (t, _, _), x in zip(items, r_or)),
                                 sources=";".join(os.path.basename(p) for _, p, _ in items)))
        for lv, items in mwpm.items():
            vals = np.array([x for _, x, _ in items])
            rows.append(dict(drift=drift, level=lv, shift=items[0][0], model="frozen_mwpm", n=len(set(p for *_, p in items)),
                             vs_oracle_mean=vals.mean(), vs_oracle_sd=vals.std(ddof=1) if len(vals) > 1 else np.nan,
                             vs_oracle_min=vals.min(), vs_oracle_max=vals.max(), vs_frozen_mwpm_mean=1.0,
                             vs_frozen_mwpm_sd=0.0, per_seed="", sources=";".join(sorted(set(os.path.basename(p) for *_, p in items)))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--distance", type=int, default=3)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--no_original", action="store_true", help="leave the original (unseeded) runs out")
    ap.add_argument("--results_dir", default=None, help="default: evaluation.results_dir of the config/profile")
    ap.add_argument("--config", default="configs/base_config.yaml")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.results_dir is None:
        from src.utils.config import load_config
        args.results_dir = load_config(args.config, args.profile)["evaluation"]["results_dir"]
    sdir = os.path.join(args.results_dir, "curves", "structured")
    t = collect(sdir, args.distance, args.seeds, not args.no_original)
    if t.empty:
        sys.exit(f"no sweep CSVs in {sdir}")
    t["model"] = pd.Categorical(t.model, ORDER, ordered=True)
    t = t.sort_values(["drift", "level", "model"])
    out = args.out or os.path.join(sdir, f"d{args.distance}_seeds_summary.csv")
    t.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    for drift in DRIFTS:
        g = t[t.drift == drift]
        if g.empty:
            continue
        cell = g.assign(v=[f"{m:.3f}" + (f"±{s:.3f}" if s == s else "") for m, s in zip(g.vs_oracle_mean, g.vs_oracle_sd)])
        w = cell.pivot_table(index=["level", "shift"], columns="model", values="v", aggfunc="first", observed=True)
        print(f"\n{drift}: LER / oracle MWPM, mean ± sd over seeds (n: "
              + ", ".join(f"{m}={int(g[g.model == m].n.max())}" for m in ORDER if (g.model == m).any()) + ")")
        print(w.to_string())
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
