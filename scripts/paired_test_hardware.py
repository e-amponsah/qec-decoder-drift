#!/usr/bin/env python3
"""
scripts/paired_test_hardware.py

Paired significance tests for the hardware decoder comparisons, from the per-shot test
predictions saved by run_hardware_finetune.py --preds_dir. Both decoders of a pair are scored on the
SAME test shots, so their errors are correlated; testing them shot by shot is much more sensitive (and
correct) than comparing two independent error rates.

For every pair (A, B) and every experiment (sample):
  ratio      = LER_A / LER_B, LER = mean over the X and Z bases (the convention of numbers.csv)
  mcnemar_p  = exact two-sided McNemar test on the discordant shots (A wrong & B right vs A right & B wrong),
               pooled over the two bases
  ci_lo/hi   = 95% paired bootstrap interval of the ratio (Poisson bootstrap, the same weights for A and B)
and for two aggregates, the mean of the per-sample ratios over
  event = samples 17-19, all = every sample
with a bootstrap interval and a two-sided bootstrap p-value for "ratio = 1".

Also the drift penalty of each decoder family and their difference:
  penalty_gnn  = ratio(gnn_ft_frozen, gnn_ft_recal), penalty_mwpm = ratio(adaptive_frozen, adaptive_recal),
  penalty_diff = penalty_gnn / penalty_mwpm (< 1: the GNN loses less to drift than matching does),
bootstrapped jointly (one set of weights per shot for all four decoders).

    python scripts/paired_test_hardware.py --preds_dir results/hardware/preds_long_v2 --tag d3_at_q5_5_r10_fixed
Output: results/hardware/paired_<tag>.csv (one row per comparison x scope)
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest

EVENT = ["sample_17", "sample_18", "sample_19"]


def load(preds_dir, tag):
    """{(sample, basis): {decoder: error vector (bool)}}"""
    out = {}
    pat = re.compile(rf"^preds_{re.escape(tag)}_([XZ])_(sample_\d+)\.npz$")
    for f in sorted(glob.glob(os.path.join(preds_dir, f"preds_{tag}_*.npz"))):
        m = pat.match(os.path.basename(f))
        if not m:
            continue
        z = np.load(f)
        obs = z["obs"].astype(bool)
        out[(m.group(2), m.group(1))] = {k: (z[k].astype(bool) != obs) for k in z.files if k not in ("obs", "test_idx")}
    return out


def boot_ler(errs, weights):
    """errs: (n, k) error matrix; weights: (reps, n) bootstrap weights -> (reps, k) weighted error rates."""
    return (weights @ errs) / weights.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds_dir", required=True)
    ap.add_argument("--tag", required=True, help="e.g. d3_at_q5_5_r10_fixed (as in the npz file names)")
    ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    E = load(args.preds_dir, args.tag)
    if not E:
        raise SystemExit(f"no preds_{args.tag}_*.npz in {args.preds_dir}")
    samples = sorted({s for s, _ in E})
    bases = sorted({b for _, b in E})
    noise = args.tag.rsplit("_", 1)[-1]
    gf, gr = f"gnn_ft_frozen_{noise}", f"gnn_ft_recal_{noise}"
    pairs = [(gf, gr), ("adaptive_frozen", "adaptive_recal"), (gf, "adaptive_recal"), (gr, "adaptive_recal"),
             (gf, "adaptive_frozen"), (gr, "adaptive_corr_recal"), (f"gnn_sim_{noise}", "adaptive_recal")]
    decs = sorted({d for p in pairs for d in p})
    missing = [d for d in decs if d not in next(iter(E.values()))]
    if missing:
        raise SystemExit(f"decoders missing from the npz files: {missing}")
    print(f"{args.tag}: {len(samples)} samples x {len(bases)} bases, {args.reps} bootstrap reps")

    # point estimates and per-sample McNemar
    ler = {(s, d): np.mean([E[(s, b)][d].mean() for b in bases]) for s in samples for d in decs}
    # bootstrap: per (sample, basis) Poisson weights shared by all decoders -> LER per rep
    rng = np.random.default_rng(args.seed)
    bl = {}   # (sample, decoder) -> (reps,) bootstrap LER (mean over bases)
    for s in samples:
        acc = np.zeros((args.reps, len(decs)))
        for b in bases:
            M = np.stack([E[(s, b)][d] for d in decs], 1).astype(np.float32)
            res = []
            for a in range(0, args.reps, args.chunk):
                w = rng.poisson(1.0, size=(min(args.chunk, args.reps - a), M.shape[0])).astype(np.float32)
                res.append(boot_ler(M, w))
            acc += np.concatenate(res) / len(bases)
        for j, d in enumerate(decs):
            bl[(s, d)] = acc[:, j]

    rows = []

    def p_boot(x):
        return float(min(1.0, 2 * min((x <= 1).mean(), (x >= 1).mean())))

    def record(comp, scope, est, bs, extra=None):
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append(dict(comparison=comp, scope=scope, ratio=est, ci_lo=lo, ci_hi=hi, p_boot=p_boot(bs), **(extra or {})))

    for A, B in pairs:
        comp = f"{A}/{B}"
        for s in samples:
            a_only = sum(int(np.sum(E[(s, b)][A] & ~E[(s, b)][B])) for b in bases)
            b_only = sum(int(np.sum(~E[(s, b)][A] & E[(s, b)][B])) for b in bases)
            p_mc = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
            record(comp, s, ler[(s, A)] / ler[(s, B)], bl[(s, A)] / bl[(s, B)],
                   dict(mcnemar_p=p_mc, a_only=a_only, b_only=b_only))
        for scope, ss in (("event", [s for s in samples if s in EVENT]), ("all", samples)):
            if ss:
                est = np.mean([ler[(s, A)] / ler[(s, B)] for s in ss])
                bs = np.mean([bl[(s, A)] / bl[(s, B)] for s in ss], 0)
                record(comp, scope, est, bs)
    # drift penalty of each family and their difference
    for scope, ss in (("event", [s for s in samples if s in EVENT]), ("all", samples)):
        if not ss:
            continue
        pg = [ler[(s, gf)] / ler[(s, gr)] for s in ss]; pm = [ler[(s, "adaptive_frozen")] / ler[(s, "adaptive_recal")] for s in ss]
        bpg = np.mean([bl[(s, gf)] / bl[(s, gr)] for s in ss], 0)
        bpm = np.mean([bl[(s, "adaptive_frozen")] / bl[(s, "adaptive_recal")] for s in ss], 0)
        record(f"penalty_diff:({gf}/{gr})/(adaptive_frozen/adaptive_recal)", scope, np.mean(pg) / np.mean(pm), bpg / bpm)

    df = pd.DataFrame(rows)
    out = args.out or os.path.join(os.path.dirname(os.path.normpath(args.preds_dir)), f"paired_{args.tag}.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(df[df.scope.isin(["event", "all"])].round(4).to_string(index=False))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
