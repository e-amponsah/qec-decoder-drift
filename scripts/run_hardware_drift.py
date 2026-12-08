"""
scripts/run_hardware_drift.py

Decode public Google surface-code data with frozen vs recalibrated priors.

For every (patch, basis, rounds) the shots of each group (sample / condition) are split once into a
calibration half and a test half (fixed seed). Every decoder is scored on the SAME test half:

  si1000            MWPM, generic SI1000 prior (no calibration at all)
  si1000_corr       correlated MWPM, SI1000 prior
  adaptive_frozen   MWPM re-weighted from the REFERENCE group's calibration half, then kept fixed
                    (calibrate once, decode later data -> exposed to drift)
  adaptive_recal    MWPM re-weighted from this group's own calibration half (recalibrated)
  adaptive_corr_frozen / adaptive_corr_recal
                    correlated MWPM on the SI1000 DEM re-weighted by those calibrated edge probabilities
  gcal_frozen       MWPM with Google's calibrated prior (RL-optimised / frequency-calibrated DEM)
                    of the REFERENCE group
  gcal              MWPM with this group's own Google calibrated prior
  gcal_corr_frozen / gcal_corr   same, correlated MWPM
  google:<pathway>  Google's released predictions (correlated matching, Harmony, Tesseract,
                    AlphaQubit 2, ... whatever the dataset ships), restricted to the test half

For the reference group frozen == recalibrated by construction (sanity check).

Drift size per group is written to <out>_shift.csv: edge-level matching-weight shift of the group's
calibrated edge probabilities vs the reference group's (same form as the simulations' weight shift),
vs the SI1000 prior, the estimation-noise floor (calibration half vs test half of the same group),
and the mean detection-event rate.

Usage (PowerShell; GOOGLE_QEC_DATA or --root points at the dataset folder):
  python scripts/run_hardware_drift.py --root "C:/.../willow_72q_set1/google_72Q_surface_code_d3_d5_set1" \
      --patches d3_at_q5_5 d5_at_q5_5 --rounds 10 30 50 70 90 --workers 4 --out results/hardware/willow_set1.csv
Re-running with the same --out skips finished (patch, basis, rounds) keys, so it can be stopped and resumed.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.hardware import google_qec as g  # noqa: E402

CALIB_PATHWAY_PREFS = (
    "correlated_matching_decoder_with_rl_optimized_prior",
    "tesseract_decoder_with_frequency_calibrated_prior",
)


def pick_calib_pathway(available, wanted=None):
    if wanted:
        return wanted if wanted in available else None
    for p in CALIB_PATHWAY_PREFS:
        if p in available:
            return p
    for p in available:
        if "rl_optimized" in p or "calibrated" in p:
            return p
    return None


def run_key(key, leaves, ref_group, n0, seed, calib_pathway, skip_corr, max_shots):
    """All groups of one (patch, basis, rounds). Returns list of row dicts."""
    patch, basis, rounds = key
    t0 = time.time()
    by_group = {l.group: l for l in leaves}
    ref = by_group.get(ref_group) or by_group[sorted(by_group)[0]]
    rows, shifts = [], []

    def load(leaf):
        dets, obs = g.load_shots(leaf.path)
        if max_shots:
            dets, obs = dets[:max_shots], obs[:max_shots]
        cal, test = g.split_halves(len(obs), seed)
        return dets, obs, cal, test

    rdets, _, rcal, _ = load(ref)
    si_dem = g.prior_dem(ref.path, "si1000")          # SI1000 circuit is the same for every group
    m_si = g.mwpm(si_dem)
    m_si_corr = None if skip_corr else g.correlated_mwpm(si_dem)
    ad_ref = g.Adaptive(si_dem, n0).calibrate(rdets[rcal])
    m_frozen = ad_ref.matcher()
    m_frozen_corr = None if skip_corr else ad_ref.correlated_matcher()
    cp = pick_calib_pathway(g.pathways(ref.path), calib_pathway)
    if cp:
        ref_cal_dem = g.prior_dem(ref.path, cp)
        m_gcal_frozen = g.mwpm(ref_cal_dem)
        m_gcal_corr_frozen = None if skip_corr else g.correlated_mwpm(ref_cal_dem)
    del rdets

    for grp in sorted(by_group):
        leaf = by_group[grp]
        dets, obs, cal, test = load(leaf)
        dt, ot = dets[test], obs[test]
        ad = g.Adaptive(si_dem, n0).calibrate(dets[cal])
        preds = {
            "si1000": g.decode(m_si, dt),
            "adaptive_frozen": g.decode(m_frozen, dt),
            "adaptive_recal": g.decode(ad.matcher(), dt),
        }
        if m_si_corr is not None:
            preds["si1000_corr"] = g.decode(m_si_corr, dt, correlated=True)
            preds["adaptive_corr_frozen"] = g.decode(m_frozen_corr, dt, correlated=True)
            preds["adaptive_corr_recal"] = g.decode(ad.correlated_matcher(), dt, correlated=True)
        shifts.append(dict(group=grp, patch=patch, distance=leaf.distance, basis=basis, rounds=rounds,
                           ref_group=ref.group, weight_shift=g.weight_shift(ad.probs, ad_ref.probs),
                           weight_shift_vs_si1000=g.weight_shift(ad.probs, ad.dem_prior),
                           # estimation-noise floor: same group, calibration half vs test half
                           weight_shift_floor=g.weight_shift(
                               g.Adaptive(si_dem, n0).calibrate(dt).probs, ad.probs),
                           det_rate=float(dets.mean())))
        avail = g.pathways(leaf.path)
        if cp and cp in avail:
            own = g.prior_dem(leaf.path, cp)
            preds["gcal_frozen"] = g.decode(m_gcal_frozen, dt)
            preds["gcal"] = g.decode(g.mwpm(own), dt)
            if not skip_corr:
                preds["gcal_corr_frozen"] = g.decode(m_gcal_corr_frozen, dt, correlated=True)
                preds["gcal_corr"] = g.decode(g.correlated_mwpm(own), dt, correlated=True)
        for pw in avail:
            try:
                gp = g.google_predictions(leaf.path, pw)
                if max_shots:
                    gp = gp[:max_shots]
                preds[f"google:{pw}"] = gp[test]
            except Exception as e:  # missing / unreadable prediction file
                print(f"  [skip] {leaf.path} {pw}: {e}", flush=True)
        for name, p in preds.items():
            n_err = int(np.count_nonzero(p != ot))
            rows.append(dict(group=grp, patch=patch, distance=leaf.distance, basis=basis, rounds=rounds,
                             shots_test=len(ot), shots_cal=len(cal), decoder=name, n_err=n_err,
                             ler=n_err / len(ot), ref_group=ref.group, n0=n0, calib_pathway=cp or ""))
    print(f"  {patch} {basis} r{rounds}: {len(by_group)} groups, {time.time() - t0:.0f}s", flush=True)
    return rows, shifts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help=f"dataset folder (default: ${g.ENV_ROOT})")
    ap.add_argument("--groups", nargs="+", default=None, help="samples / conditions to use (default: all)")
    ap.add_argument("--patches", nargs="+", default=None)
    ap.add_argument("--bases", nargs="+", default=["X", "Z"])
    ap.add_argument("--rounds", nargs="+", type=int, default=None)
    ap.add_argument("--ref", default=None, help="reference group for the frozen decoders (default: first)")
    ap.add_argument("--n0", type=float, default=1e3, help="adaptive prior strength")
    ap.add_argument("--seed", type=int, default=0, help="calibration/test split seed")
    ap.add_argument("--calib_pathway", default=None, help="Google calibrated-prior pathway (default: auto)")
    ap.add_argument("--skip_corr", action="store_true", help="skip correlated matching (faster)")
    ap.add_argument("--max_shots", type=int, default=None, help="use only the first N shots (quick test)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results/hardware/hardware_drift.csv")
    ap.add_argument("--list", action="store_true", help="only list what would be decoded")
    args = ap.parse_args()

    root = g.default_root(args.root)
    leaves = g.discover(root, args.groups, args.patches, args.bases, args.rounds)
    if not leaves:
        sys.exit(f"No data found under {root} for these filters")
    keys = defaultdict(list)
    for l in leaves:
        keys[(l.patch, l.basis, l.rounds)].append(l)
    groups = sorted({l.group for l in leaves})
    ref = args.ref or groups[0]
    print(f"{len(leaves)} instances | {len(groups)} groups ({groups[0]} .. {groups[-1]}) | ref = {ref} | "
          f"{len(keys)} (patch, basis, rounds) keys")
    if args.list:
        for k, v in sorted(keys.items()):
            print(f"  {k}: {len(v)} groups, {v[0].shots} shots")
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        done = set(zip(prev.patch, prev.basis, prev.rounds))
    todo = [k for k in sorted(keys) if k not in done]
    print(f"{len(done)} keys already in {args.out}; {len(todo)} to run")

    shift_out = os.path.splitext(args.out)[0] + "_shift.csv"

    def write(res):
        rows, shifts = res
        pd.DataFrame(rows).to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)
        pd.DataFrame(shifts).to_csv(shift_out, mode="a", header=not os.path.exists(shift_out), index=False)

    common = (ref, args.n0, args.seed, args.calib_pathway, args.skip_corr, args.max_shots)
    if args.workers <= 1:
        for k in todo:
            write(run_key(k, keys[k], *common))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_key, k, keys[k], *common): k for k in todo}
            for f in as_completed(futs):
                write(f.result())
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
