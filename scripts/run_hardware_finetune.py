"""
scripts/run_hardware_finetune.py

Does a learned decoder fine-tuned to a device lose ground as the real device drifts?

Willow set 1 (samples 05-20, ~15 h, one after another). For one patch and round count, per basis:
  1. pre-train a GNN on simulated shots of Google's own circuit_noisy_si1000.stim for that experiment, with
     every noise probability scaled so the simulated detection-event rate matches the reference sample's real
     rate (the released SI1000 circuit is ~2x quieter than the device);
     --noise fixed: at that matched level; range: matched level x a factor drawn log-uniformly in
     [--range_lo, --range_hi] per pool member;
  2. fine-tune it on the REFERENCE sample's calibration half (real detection events), mixed with simulated
     shots (--real_frac), early-stopped on a held-out tenth of that half;
  3. optionally (--recal) fine-tune the pre-trained model on EVERY sample's own calibration half instead;
  4. score every model on every sample's test half -- the same shots run_hardware_drift.py scores
     (same split seed), so the rows join with its CSV.

Rows (same columns as run_hardware_drift.py): decoder = gnn_sim_<noise> / gnn_ft_frozen_<noise> /
gnn_ft_recal_<noise>. Checkpoints go to --ckpt_dir; a rerun reuses a pre-trained checkpoint, the
reference fine-tune and every per-sample re-fine-tune (ft_<tag>_<basis>_<sample>.pt) unless --retrain.

--preds_dir DIR saves, per sample and basis, the per-shot predictions on the test half
(DIR/preds_<tag>_<basis>_<sample>.npz: test_idx, obs, and one bool array per decoder), together with the
matching decoders of run_hardware_drift.py on the same shots (si1000, adaptive_frozen, adaptive_recal,
adaptive_corr_frozen, adaptive_corr_recal; prior strength --n0), so scripts/paired_test_hardware.py can
compare any two decoders shot by shot.

  python scripts/run_hardware_finetune.py --root "<willow set1 folder>" --patch d3_at_q5_5 --rounds 10 --noise range
  python scripts/run_hardware_finetune.py --summarize results/hardware/willow_gnn_d3_at_q5_5_r10_range.csv \
      --compare results/hardware/willow_set1_v2.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import stim
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.hardware import google_qec as g  # noqa: E402
from src.hardware.learned import (CircuitStream, HardwareGNN, sim_batches, mixed_batches,
                                  match_noise_scale, scale_circuit_noise)  # noqa: E402


def log(*a):
    print(*a, flush=True)


def real_split(dets, obs, seed):
    """Calibration half -> (train 90%, val 10%); test half. Same calibration/test split as run_hardware_drift."""
    cal, test = g.split_halves(len(obs), seed)
    rng = np.random.default_rng(seed + 7)
    cal = rng.permutation(cal)
    nv = max(1, len(cal) // 10)
    return cal[nv:], cal[:nv], test


def setup_mwpm(ref_path, rdets, n0, split_seed):
    """Matching decoders exactly as run_hardware_drift.py builds them: SI1000 prior of the reference
    experiment, adaptive MWPM calibrated on the reference's calibration half (frozen)."""
    si_dem = g.prior_dem(ref_path, "si1000")
    rcal, _ = g.split_halves(len(rdets), split_seed)
    ad_ref = g.Adaptive(si_dem, n0).calibrate(rdets[rcal])
    return dict(si_dem=si_dem, n0=n0, split_seed=split_seed, m_si=g.mwpm(si_dem), m_frozen=ad_ref.matcher(),
                m_frozen_corr=ad_ref.correlated_matcher())


def mwpm_predictions(mw, dets, te, tr, va):
    """Per-shot predictions of the matching decoders on the test half; the recalibrated ones use this
    sample's calibration half (= tr + va, the same shots run_hardware_drift.py calibrates on)."""
    cal, test = g.split_halves(len(dets), mw["split_seed"])
    assert np.array_equal(np.sort(te), test) and np.array_equal(np.sort(np.concatenate([tr, va])), cal)
    dt = dets[te]
    ad = g.Adaptive(mw["si_dem"], mw["n0"]).calibrate(dets[cal])
    return {"si1000": g.decode(mw["m_si"], dt),
            "adaptive_frozen": g.decode(mw["m_frozen"], dt),
            "adaptive_recal": g.decode(ad.matcher(), dt),
            "adaptive_corr_frozen": g.decode(mw["m_frozen_corr"], dt, correlated=True),
            "adaptive_corr_recal": g.decode(ad.correlated_matcher(), dt, correlated=True)}


def run(args):
    root = g.default_root(args.root)
    leaves = g.discover(root, None, [args.patch], args.bases, [args.rounds])
    by = {(l.group, l.basis): l for l in leaves}
    groups = sorted({l.group for l in leaves})
    ref = args.ref or groups[0]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    log(f"{len(groups)} samples ({groups[0]}..{groups[-1]}), ref {ref}, patch {args.patch}, r{args.rounds}, "
        f"noise {args.noise}, device {device}")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    if args.preds_dir:
        os.makedirs(args.preds_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tag = f"{args.patch}_r{args.rounds}_{args.noise}"
    scale = (args.range_lo, args.range_hi) if args.noise == "range" else None
    rows = []
    for basis in args.bases:
        if (ref, basis) not in by:
            continue
        t0 = time.time()
        rleaf = by[(ref, basis)]
        si1000 = stim.Circuit.from_file(os.path.join(rleaf.path, "circuit_noisy_si1000.stim"))
        rd, ro = g.load_shots(rleaf.path)
        s0 = args.noise_scale or match_noise_scale(si1000, float(rd.mean()), seed=args.seed)
        noisy = scale_circuit_noise(si1000, s0)
        log(f"  [{basis}] real detection rate {rd.mean():.4f} -> SI1000 noise x{s0:.2f}")
        net = HardwareGNN(noisy, hidden_dim=args.hidden, num_layers=args.layers, device=device)
        stream = CircuitStream(noisy, scale, pool_size=args.pool, seed=args.seed + (basis == "X"))
        rtr, rva, _ = real_split(rd, ro, args.split_seed)
        sim_val = CircuitStream(noisy, None, seed=args.seed + 100).sample(args.sim_val)
        mw = setup_mwpm(rleaf.path, rd, args.n0, args.split_seed) if args.preds_dir else None

        # 1. pre-train in simulation (selected on simulated validation shots of the nominal circuit)
        pre_ck = os.path.join(args.ckpt_dir, f"pre_{tag}_{basis}.pt")
        if os.path.exists(pre_ck) and not args.retrain:
            net.load_state(torch.load(pre_ck, map_location="cpu")); log(f"  [{basis}] pre-trained model loaded")
        else:
            steps = args.pre_epochs * (args.shots_per_epoch // args.batch)
            log(f"  [{basis}] pre-training: {steps} steps x {args.batch} shots ({args.noise} noise)")
            res = net.train(sim_batches(stream, args.batch, refresh_every=args.shots_per_epoch // args.batch),
                            steps, args.lr, val=sim_val, eval_every=args.shots_per_epoch // args.batch, log=log,
                            tag=f"[{basis}] pre")
            torch.save(net.state(), pre_ck)
            json.dump(res["history"], open(pre_ck.replace(".pt", "_history.json"), "w"))
        pre_state = net.state()
        log(f"  [{basis}] sim-only: sim val LER {net.ler(*sim_val):.4f}, real val LER {net.ler(rd[rva], ro[rva]):.4f}")

        def finetune(dets, obs, tr, va, seed, name):
            m = net.clone(); m.load_state(pre_state)
            steps = max(1, int(args.ft_epochs * len(tr) / max(1, round(args.batch * args.real_frac))))
            m.train(mixed_batches(dets[tr], obs[tr], stream, args.batch, args.real_frac, seed), steps, args.ft_lr,
                    val=(dets[va], obs[va]), eval_every=max(1, steps // 10), log=lambda *a: None, tag=name)
            return m

        # 2. fine-tune once on the reference sample
        ft_ck = os.path.join(args.ckpt_dir, f"ft_{tag}_{basis}_{ref}.pt")
        ft = net.clone()
        if os.path.exists(ft_ck) and not args.retrain:
            ft.load_state(torch.load(ft_ck, map_location="cpu"))
        else:
            ft = finetune(rd, ro, rtr, rva, args.seed, f"[{basis}] ft {ref}")
            torch.save(ft.state(), ft_ck)
        log(f"  [{basis}] fine-tuned on {ref}: real val LER {ft.ler(rd[rva], ro[rva]):.4f}")
        del rd

        # 3./4. score every sample's test half
        for grp in groups:
            if (grp, basis) not in by:
                continue
            leaf = by[(grp, basis)]
            d, o = g.load_shots(leaf.path)
            tr, va, te = real_split(d, o, args.split_seed)
            models = {f"gnn_sim_{args.noise}": net, f"gnn_ft_frozen_{args.noise}": ft}
            if args.recal:
                if grp == ref:
                    models[f"gnn_ft_recal_{args.noise}"] = ft
                else:
                    rc_ck = os.path.join(args.ckpt_dir, f"ft_{tag}_{basis}_{grp}.pt")
                    if os.path.exists(rc_ck) and not args.retrain:
                        rc = net.clone(); rc.load_state(torch.load(rc_ck, map_location="cpu"))
                    else:
                        rc = finetune(d, o, tr, va, args.seed, grp)
                        torch.save(rc.state(), rc_ck)
                    models[f"gnn_ft_recal_{args.noise}"] = rc
            preds = {name: m.predict(d[te]) for name, m in models.items()}
            if args.preds_dir:
                preds_mwpm = mwpm_predictions(mw, d, te, tr, va)
                np.savez_compressed(os.path.join(args.preds_dir, f"preds_{tag}_{basis}_{grp}.npz"), test_idx=te,
                                    obs=o[te], **{k: v.astype(bool) for k, v in {**preds, **preds_mwpm}.items()})
            for name, m in models.items():
                n_err = int(np.count_nonzero(preds[name] != o[te]))
                rows.append(dict(group=grp, patch=args.patch, distance=leaf.distance, basis=basis, rounds=args.rounds,
                                 shots_test=len(te), shots_cal=len(tr) + len(va), decoder=name, n_err=n_err,
                                 ler=n_err / len(te), ref_group=ref, n0=np.nan, calib_pathway=""))
            log(f"  [{basis}] {grp}: " + "  ".join(f"{r['decoder']} {r['ler']:.4f}" for r in rows[-len(models):]))
            pd.DataFrame(rows).to_csv(args.out, index=False)
        log(f"  [{basis}] done in {(time.time() - t0) / 60:.1f} min")
    log(f"saved -> {args.out}")


def summarize(path, compare):
    df = pd.read_csv(path)
    if compare:
        c = pd.read_csv(compare)
        c = c[c.patch.isin(df.patch.unique()) & c.rounds.isin(df.rounds.unique()) & c.basis.isin(df.basis.unique())]
        df = pd.concat([df, c], ignore_index=True)
    piv = df.pivot_table(index=["patch", "rounds", "group"], columns="decoder", values="ler", aggfunc="mean")
    ref = "adaptive_recal" if "adaptive_recal" in piv.columns else None
    keep = [k for k in piv.columns if k.startswith("gnn_")] + [k for k in (
        "si1000", "adaptive_frozen", "adaptive_recal", "si1000_corr", "adaptive_corr_recal",
        "google:correlated_matching_decoder_with_rl_optimized_prior", "google:harmony_decoder_with_rl_optimized_prior")
        if k in piv.columns]
    piv = piv[keep].rename(columns=lambda k: k.replace("google:correlated_matching_decoder_with_rl_optimized_prior",
                                                       "G_corr_rl").replace("google:harmony_decoder_with_rl_optimized_prior",
                                                                            "G_harmony_rl"))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("LER (mean of X and Z bases):")
    print(piv.round(4).to_string())
    if ref:
        rel = piv.div(piv[ref], axis=0)
        print(f"\nLER / LER[{ref}]:")
        print(rel.round(3).to_string())
        print("\nmean over samples:", rel.mean().round(3).to_dict())
        late = [i for i in rel.index if i[2] in ("sample_17", "sample_18", "sample_19")]
        if late:
            print("drift event (samples 17-19):", rel.loc[late].mean().round(3).to_dict())
    out = os.path.splitext(path)[0] + "_summary.csv"
    piv.to_csv(out)
    print(f"saved -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help=f"Willow set1 folder (default: ${g.ENV_ROOT})")
    ap.add_argument("--patch", default="d3_at_q5_5")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--bases", nargs="+", default=["X", "Z"])
    ap.add_argument("--ref", default=None, help="sample to fine-tune once on (default: first)")
    ap.add_argument("--noise", choices=["fixed", "range"], default="range")
    ap.add_argument("--range_lo", type=float, default=0.5)
    ap.add_argument("--range_hi", type=float, default=2.0)
    ap.add_argument("--pool", type=int, default=8, help="noise scales per refresh (range)")
    ap.add_argument("--noise_scale", type=float, default=None,
                    help="SI1000 noise multiplier for pre-training (default: match the reference sample's detection rate)")
    ap.add_argument("--pre_epochs", type=int, default=20)
    ap.add_argument("--shots_per_epoch", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ft_epochs", type=float, default=8, help="passes over the real training shots")
    ap.add_argument("--ft_lr", type=float, default=1e-4)
    ap.add_argument("--real_frac", type=float, default=0.5, help="share of real shots in fine-tuning batches")
    ap.add_argument("--sim_val", type=int, default=20_000)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--recal", action="store_true", help="also fine-tune on every sample's own calibration half")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_seed", type=int, default=0, help="must match run_hardware_drift --seed")
    ap.add_argument("--device", default=None)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--ckpt_dir", default="results/hardware/checkpoints")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preds_dir", default=None, help="save per-shot test predictions (+ matching decoders) here")
    ap.add_argument("--n0", type=float, default=1e3, help="adaptive MWPM prior strength for --preds_dir (as run_hardware_drift)")
    ap.add_argument("--summarize", default=None)
    ap.add_argument("--compare", default=None, help="run_hardware_drift CSV to compare against")
    args = ap.parse_args()
    if args.summarize:
        return summarize(args.summarize, args.compare)
    args.out = args.out or f"results/hardware/willow_gnn_{args.patch}_r{args.rounds}_{args.noise}.csv"
    run(args)
    summarize(args.out, args.compare)


if __name__ == "__main__":
    main()
