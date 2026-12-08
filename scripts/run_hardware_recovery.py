"""
scripts/run_hardware_recovery.py

Hardware version of the recovery curves: how many calibration shots from the drifted experiment does
a frozen decoder need before it decodes as well as a fully recalibrated one?

For each (patch, basis, rounds) and target group (e.g. sample_18, the drift event of the Willow set):
  start   = adaptive MWPM calibrated on the reference group (frozen decoder),
  N shots = recalibrate from the target's calibration half, prior = the frozen probabilities
            with strength n0:  p = (N * estimate + n0 * p_frozen) / (N + n0),
  full    = all of the target's calibration half (25k shots in the Willow set).
Every point is scored on the target's test half. Each N is repeated on --reps random subsets.

  python scripts/run_hardware_recovery.py --patches d3_at_q5_5 d5_at_q5_5 --targets sample_17 sample_18 sample_19 \
      --rounds 30 50 --out results/hardware/willow_recovery.csv
  python scripts/run_hardware_recovery.py --summarize results/hardware/willow_recovery.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.hardware import google_qec as g  # noqa: E402

DEFAULT_N = [0, 100, 300, 1000, 3000, 10000]


def shots_to_close(ns, ler, frac=0.9):
    """Smallest N (log-interpolated) at which frac of the gap ler[N=0] -> ler[full] is closed;
    nan if the gap is below noise or never closed. ns ascending, last entry = full calibration."""
    ns, ler = np.asarray(ns, float), np.asarray(ler, float)
    gap = ler[0] - ler[-1]
    if gap <= 0:
        return float("nan")
    target = ler[0] - frac * gap
    for k in range(1, len(ns)):
        if ler[k] <= target:
            a, b = ler[k - 1], ler[k]
            if ns[k - 1] <= 0:
                return float(ns[k])
            t = (a - target) / (a - b) if a != b else 1.0
            return float(np.exp(np.log(ns[k - 1]) + t * (np.log(ns[k]) - np.log(ns[k - 1]))))
    return float("nan")


def run(args):
    root = g.default_root(args.root)
    leaves = g.discover(root, None, args.patches, args.bases, args.rounds)
    by = {(l.group, l.patch, l.basis, l.rounds): l for l in leaves}
    groups = sorted({l.group for l in leaves})
    ref = args.ref or groups[0]
    rows = []
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for (grp, patch, basis, rounds), leaf in sorted(by.items()):
        if grp not in args.targets or (ref, patch, basis, rounds) not in by:
            continue
        t0 = time.time()
        rd, _ = g.load_shots(by[(ref, patch, basis, rounds)].path)
        rcal, _ = g.split_halves(len(rd), args.seed)
        dem = g.prior_dem(leaf.path, "si1000")
        frozen = g.Adaptive(dem, args.n0).calibrate(rd[rcal]).probs
        del rd
        dets, obs = g.load_shots(leaf.path)
        cal, test = g.split_halves(len(obs), args.seed)
        dt, ot = dets[test], obs[test]
        rng = np.random.default_rng(args.seed + 1)
        ns = [n for n in args.n if n < len(cal)] + [len(cal)]
        for n in ns:
            for rep in range(1 if n in (0, len(cal)) else args.reps):
                ad = g.Adaptive(dem, args.n0, prior_probs=frozen)
                if n:
                    ad.calibrate(dets[np.sort(rng.choice(cal, n, replace=False))])
                n_err = int(np.count_nonzero(g.decode(ad.matcher(), dt) != ot))
                rows.append(dict(group=grp, patch=patch, basis=basis, rounds=rounds, ref_group=ref, n_cal=n,
                                 full=n == len(cal), rep=rep, n0=args.n0, shots_test=len(ot), n_err=n_err,
                                 ler=n_err / len(ot)))
        print(f"  {grp} {patch} {basis} r{rounds}: {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"saved -> {args.out}")


def summarize(path, frac):
    df = pd.read_csv(path)
    pd.set_option("display.width", 200)
    keys = ["group", "patch", "basis", "rounds"]
    mean = df.groupby(keys + ["n_cal"]).ler.mean().reset_index()
    out = []
    for k, sub in mean.groupby(keys):
        sub = sub.sort_values("n_cal")
        frozen, full = sub.ler.iloc[0], sub.ler.iloc[-1]
        n_test = df[(df[keys] == pd.Series(dict(zip(keys, k)))).all(axis=1)].shots_test.iloc[0]
        # gap in standard errors (paired: both decoders scored on the same shots, so this is conservative)
        se = np.sqrt(2 * full * (1 - full) / n_test)
        sig = (frozen - full) / se if se > 0 else float("nan")
        s90 = shots_to_close(sub.n_cal.values, sub.ler.values, frac) if sig >= 2 else float("nan")
        out.append(dict(zip(keys, k), ler_frozen=frozen, ler_full=full, gap_pct=100 * (frozen / full - 1),
                        gap_sigma=sig, shots_to_90=s90))
    res = pd.DataFrame(out)
    print(res.round(5).to_string(index=False))
    print(f"(shots_to_90 only where the frozen-to-full gap is >= 2 standard errors)")
    print("\nLER / LER[full] by calibration shots (mean over reps):")
    piv = mean.pivot_table(index=keys, columns="n_cal", values="ler")
    print(piv.div(piv[piv.columns.max()], axis=0).round(3).to_string())
    res.to_csv(os.path.splitext(path)[0] + "_summary.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--patches", nargs="+", default=None)
    ap.add_argument("--bases", nargs="+", default=["X", "Z"])
    ap.add_argument("--rounds", nargs="+", type=int, default=[30, 50])
    ap.add_argument("--targets", nargs="+", default=["sample_18"])
    ap.add_argument("--ref", default=None)
    ap.add_argument("--n", nargs="+", type=int, default=DEFAULT_N)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n0", type=float, default=1e3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=0.9)
    ap.add_argument("--out", default="results/hardware/hardware_recovery.csv")
    ap.add_argument("--summarize", default=None, help="only summarise this CSV")
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize, args.frac)
    else:
        run(args)
        summarize(args.out, args.frac)


if __name__ == "__main__":
    main()
