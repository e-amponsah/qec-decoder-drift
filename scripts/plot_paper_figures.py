#!/usr/bin/env python3
"""
scripts/plot_paper_figures.py

Draws the paper's figures from the result files only (same inputs as scripts/paper_numbers.py):

  fig1_drift_taxonomy.png          <- src/circuits/noise_model.py (drift builders), si1000/curves/recovery/d{3,5}_recovery_cost.csv
  fig2_sim_drift_types.png         <- si1000/curves/structured/d3_seeds_summary.csv
  figS2_d5_drift_types.png         <- si1000/curves/structured/d5_<drift>_{long,range_long,cond_long_oraclefeats}.csv
  fig3_sim_recovery.png            <- si1000/curves/recovery/d{3,5}_<drift>.csv, d{3,5}_recovery_cost.csv
  fig4_calibration_information.png <- si1000/curves/structured/d3_seeds_summary.csv,
                                      si1000/curves/recovery/d3_<drift>.csv,
                                      si1000/curves/calibration_probe/d3_<drift>_cond*.csv (if present)
  fig5_hardware_drift.png          <- hardware/willow_set1_v2.csv, willow_set1_v2_shift.csv
  fig6_hardware_recovery.png       <- hardware/willow_recovery.csv, willow_recovery_n0_1e4.csv
  fig7_hardware_decoder_ranking.png<- hardware/willow_set1_v2.csv, hardware/rl_control.csv
  figS1_transformer_check.png      <- si1000/curves/structured/d3_seeds_summary.csv (tfm_fixed, tfm_range)
  fig8_hardware_gnn_finetune.png   <- hardware/willow_gnn_d3_at_q5_5_r10_{fixed,range}[_long_v2|_long].csv + willow_set1_v2.csv

Sized for a double-column journal page (7.2 in wide, smallest text 7 pt), 400 dpi PNG.

    python scripts/plot_paper_figures.py                       # all figures, results/ -> results/figures/paper/
    python scripts/plot_paper_figures.py --only fig2 fig8
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "pdf.fonttype": 42, "xtick.direction": "out", "ytick.direction": "out"})
EVENT = (16.5, 19.5)
HW_EVENT_SHIFT = (0.07, 0.12)   # drawn on Fig 2; matches hw_willow.*.shift.event_max (paper_numbers)
# Marker per decoder, so that figures can be read without colour (WCAG 2.2: meaning not by colour alone)
MODEL_M = {"frozen_mwpm": "s", "adaptive_mwpm": "P", "fixed": "v", "long": "v", "range": "o", "range_long": "o",
           "cond": "D", "cond_oraclefeats": "D", "cond_long_oraclefeats": "D", "tfm_fixed": "v", "tfm_range": "o"}


def letter(ax, s, dx=-0.18, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def fig2(R, out):
    S = pd.read_csv(os.path.join(R, "si1000/curves/structured/d3_seeds_summary.csv"))
    C = {"frozen_mwpm": "#6E6E6E", "fixed": "#56B4E9", "range": "#D55E00", "cond_oraclefeats": "#009E73"}
    n = S.groupby("model").n.max()
    NAMES = {"frozen_mwpm": "MWPM, frozen", "fixed": f"GNN, single noise level ({n.get('fixed', 0)} runs)",
             "range": f"GNN, noise-range training ({n.get('range', 0)} runs)",
             "cond_oraclefeats": f"GNN, conditioned on true noise ({n.get('cond_oraclefeats', 0)} runs)"}
    T = {"d0_global": "Global scaling", "d1_readout": "Readout", "d2_hotspot": "Defective qubit", "d3_bias": "Z bias",
         "d4_gradient": "Spatial gradient", "d5_intra_run": "Within-run ramp", "d6_correlated": "New crosstalk"}
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.0), sharey=True)
    axes = axes.ravel()
    for ax, dr in zip(axes, T):
        g = S[S.drift == dr]
        if dr == "d0_global":
            g = g[g.level >= 1.0]
        ax.axhline(1.0, color="0.3", lw=0.6, ls=(0, (3, 2)))
        for m in ("frozen_mwpm", "fixed", "cond_oraclefeats", "range"):
            s = g[g.model == m].sort_values("level")
            ax.errorbar(s["shift"], s.vs_oracle_mean, yerr=None if m == "frozen_mwpm" else s.vs_oracle_sd.fillna(0),
                        fmt="-" + MODEL_M[m], color=C[m], ms=2.8, lw=1.6 if m == "range" else 1.1, elinewidth=0.8, capsize=1.5,
                        zorder=3 if m == "range" else 2)
        ax.set_title(T[dr]); ax.margins(x=0.05)
        x0, x1 = ax.get_xlim()
        if x1 > HW_EVENT_SHIFT[0]:
            ax.axvspan(HW_EVENT_SHIFT[0], min(HW_EVENT_SHIFT[1], x1), color="0.88", lw=0, zorder=0)
        ax.set_xlim(x0, x1)
    for ax in axes[[0, 4]]:
        ax.set_ylabel("LER / oracle MWPM")
    fig.supxlabel("Matching-weight shift", fontsize=9, y=0.01)
    axes[7].axis("off")
    ks = ("frozen_mwpm", "fixed", "range", "cond_oraclefeats")
    h = [Line2D([], [], color=C[k], marker=MODEL_M[k], ms=3, lw=1.6 if k == "range" else 1.1) for k in ks]
    h += [Line2D([], [], color="0.3", lw=0.6, ls=(0, (3, 2))), Patch(color="0.88")]
    axes[7].legend(h, [NAMES[k] for k in ks] + ["MWPM with true noise", "Drift event on Willow\n(experiments 17–19)"],
                   loc="center left", handlelength=1.8, borderaxespad=0)
    for ax, l in zip(axes[:7], "abcdefg"):
        letter(ax, l)
    fig.tight_layout(w_pad=0.6, h_pad=0.9)
    fig.savefig(out); plt.close(fig)


def figS2(R, out):
    """Fig. S2, Fig. 2 at distance 5: frozen MWPM and the d=5 GNN variants against drift size, LER / oracle MWPM.
    Noise-range model (x0.25-4): mean +- sd over its three training runs; every other model has one run.
    Every point uses 10^6 test shots per basis."""
    base = os.path.join(R, "si1000/curves/structured")
    RUNS = ("range_long", "range_long_s1", "range_long_s2")
    C = {"frozen_mwpm": "#6E6E6E", "long": "#56B4E9", "range_long": "#D55E00", "range8_long": "#CC79A7",
         "cond_long_oraclefeats": "#009E73"}
    MK = dict(MODEL_M, range8_long="^")
    NAMES = {"frozen_mwpm": "MWPM, frozen", "long": "GNN, single noise level (1 run)",
             "range_long": f"GNN, noise range ×0.25–4 ({len(RUNS)} runs)",
             "range8_long": "GNN, noise range ×0.25–8 (1 run)",
             "cond_long_oraclefeats": "GNN, conditioned on true noise (1 run)"}
    T = DRIFT_T
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.0), sharey=True)
    axes = axes.ravel()
    for ax, dr in zip(axes, T):
        def rd(tag):
            d = pd.read_csv(os.path.join(base, f"d5_{dr}_{tag}.csv"))
            return d[d.level >= 1.0] if dr == "d0_global" else d
        ax.axhline(1.0, color="0.3", lw=0.6, ls=(0, (3, 2)))
        d = rd("long")
        for dec, m in (("mwpm", "frozen_mwpm"), ("gnn", "long")):
            t = d[d.decoder == dec].sort_values("level")
            ax.plot(t.weight_shift, t.ratio_vs_oracle, "-" + MK[m], color=C[m], ms=2.8, lw=1.1, zorder=2)
        for tag in ("cond_long_oraclefeats", "range8_long"):
            t = rd(tag); t = t[t.decoder == "gnn"].sort_values("level")
            ax.plot(t.weight_shift, t.ratio_vs_oracle, "-" + MK[tag], color=C[tag], ms=2.8, lw=1.1, zorder=2,
                    mfc="white" if tag == "range8_long" else C[tag])
        rr = pd.concat([rd(t).assign(run=t) for t in RUNS])
        rr = rr[rr.decoder == "gnn"].groupby("level").agg(x=("weight_shift", "first"), m=("ratio_vs_oracle", "mean"),
                                                          sd=("ratio_vs_oracle", "std")).reset_index()
        ax.errorbar(rr.x, rr.m, yerr=rr.sd, fmt="-" + MK["range_long"], color=C["range_long"], ms=2.8, lw=1.6,
                    elinewidth=0.8, capsize=1.5, zorder=3)
        ax.set_title(T[dr]); ax.margins(x=0.05)
        x0, x1 = ax.get_xlim()
        if x1 > HW_EVENT_SHIFT[0]:
            ax.axvspan(HW_EVENT_SHIFT[0], min(HW_EVENT_SHIFT[1], x1), color="0.88", lw=0, zorder=0)
        ax.set_xlim(x0, x1)
    for ax in axes[[0, 4]]:
        ax.set_ylabel("LER / oracle MWPM")
    fig.supxlabel("Matching-weight shift", fontsize=9, y=0.01)
    axes[7].axis("off")
    ks = ("frozen_mwpm", "long", "range_long", "range8_long", "cond_long_oraclefeats")
    h = [Line2D([], [], color=C[k], marker=MK[k], ms=3, lw=1.6 if k == "range_long" else 1.1,
                mfc="white" if k == "range8_long" else C[k]) for k in ks]
    h += [Line2D([], [], color="0.3", lw=0.6, ls=(0, (3, 2))), Patch(color="0.88")]
    axes[7].legend(h, [NAMES[k] for k in ks] + ["MWPM with true noise", "Drift event on Willow\n(experiments 17–19)"],
                   loc="center left", handlelength=1.8, borderaxespad=0)
    for ax, l in zip(axes[:7], "abcdefg"):
        letter(ax, l)
    fig.tight_layout(w_pad=0.6, h_pad=0.9)
    fig.savefig(out); plt.close(fig)


def _eps(df):
    from src.hardware.google_qec import fit_error_per_cycle
    rows = []
    for (g, p, b, d), t in df[df.rounds >= 10].groupby(["group", "patch", "basis", "decoder"]):
        if t.rounds.nunique() >= 2:
            rows.append(dict(group=g, patch=p, decoder=d, eps=fit_error_per_cycle(t.rounds, t.ler)[0]))
    return pd.DataFrame(rows).groupby(["patch", "group", "decoder"]).eps.mean().unstack("decoder").reset_index()


def fig5(R, out):
    e = _eps(pd.read_csv(os.path.join(R, "hardware/willow_set1_v2.csv")))
    e["s"] = e.group.str[-2:].astype(int)
    sh = pd.read_csv(os.path.join(R, "hardware/willow_set1_v2_shift.csv"))
    sh = sh.groupby(["patch", "group"])[["weight_shift", "weight_shift_floor"]].mean().reset_index()
    sh["s"] = sh.group.str[-2:].astype(int)
    DEC = [("si1000", "MWPM, SI1000 prior", "#B0B0B0"), ("adaptive_frozen", "MWPM, calibrated once (experiment 05)", "#56B4E9"),
           ("adaptive_recal", "MWPM, recalibrated on each experiment", "#0072B2"),
           ("adaptive_corr_recal", "Correlated MWPM, recalibrated on each experiment", "#009E73"),
           ("google:harmony_decoder_with_rl_optimized_prior", "Harmony ensemble, RL prior (Google)", "#CC79A7")]
    DM = {"si1000": "v", "adaptive_frozen": "s", "adaptive_recal": "P", "adaptive_corr_recal": "D",
          "google:harmony_decoder_with_rl_optimized_prior": "*"}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, patch, ttl in ((axes[0], "d3_at_q5_5", "Distance 3"), (axes[1], "d5_at_q5_5", "Distance 5")):
        t = e[e.patch == patch].sort_values("s")
        ax.axvspan(*EVENT, color="0.92", lw=0, zorder=0)
        for k, _, c in DEC:
            ax.plot(t.s, t[k] * 1e3, "-" + DM[k], color=c, ms=2.5, lw=1.6 if k == "adaptive_recal" else 1.1)
        ax.set_title(ttl); ax.set_xticks([5, 8, 11, 14, 17, 20]); ax.margins(x=0.03, y=0.06)
    axes[0].set_ylabel("Logical error per cycle (×10⁻³)")
    ax = axes[2]
    ax.axvspan(*EVENT, color="0.92", lw=0, zorder=0)
    for patch, c, lab, mk in (("d3_at_q5_5", "#E69F00", "d = 3", "o"), ("d5_at_q5_5", "#7F3C8D", "d = 5", "s")):
        t = sh[sh.patch == patch].sort_values("s")
        ax.plot(t.s, t.weight_shift, "-" + mk, color=c, ms=2.5, lw=1.3, label=lab)
    fl = sh[sh.s > 5].weight_shift_floor.max()
    ax.axhline(fl, color="0.4", lw=0.7, ls=(0, (3, 2)))
    ax.text(9, fl - 0.005, "estimation-noise floor", fontsize=7, color="0.35", va="top")
    ax.set_title("Drift size relative to experiment 05"); ax.set_ylabel("Matching-weight shift")
    ax.set_xticks([5, 8, 11, 14, 17, 20]); ax.set_ylim(0, None); ax.margins(x=0.03); ax.legend(loc="upper left")
    for a in axes:
        a.set_xlabel("Experiment (time order)")
    fig.legend([Line2D([], [], color=c, marker=DM[k], ms=3, lw=1.6 if k == "adaptive_recal" else 1.1) for k, _, c in DEC],
               [n for _, n, _ in DEC], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.13, 1, 0.97), w_pad=2.2)
    for a, l in zip(axes, "abc"):
        letter(a, l, dx=-0.33, dy=1.06)
    fig.savefig(out); plt.close(fig)


def fig6(R, out):
    def prep(df):
        k = ["group", "patch", "basis", "rounds"]
        m = df.groupby(k + ["n_cal"]).ler.mean().reset_index()
        full = m[m.n_cal == m.groupby(k).n_cal.transform("max")].set_index(k).ler
        m["rel"] = m.ler / m.set_index(k).index.map(full).values
        return m
    SC = {"sample_17": "#E69F00", "sample_18": "#D55E00", "sample_19": "#7F3C8D"}
    SM = {"sample_17": "o", "sample_18": "s", "sample_19": "^"}
    X0 = 30
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, name, ttl in ((axes[0], "willow_recovery.csv", "Weak prior (n₀ = 10³)"),
                          (axes[1], "willow_recovery_n0_1e4.csv", "Strong prior (n₀ = 10⁴)")):
        m = prep(pd.read_csv(os.path.join(R, "hardware", name))); m = m[m.patch == "d5_at_q5_5"]
        ax.axhline(1.0, color="0.3", lw=0.6, ls=(0, (3, 2)))
        for g, c in SC.items():
            sub = m[m.group == g]
            for _, t in sub.groupby(["basis", "rounds"]):
                t = t.sort_values("n_cal"); ax.plot(np.where(t.n_cal == 0, X0, t.n_cal), t.rel, color=c, lw=0.5, alpha=0.35)
            mm = sub.groupby("n_cal").rel.mean().reset_index()
            ax.plot(np.where(mm.n_cal == 0, X0, mm.n_cal), mm.rel, "-" + SM[g], color=c, lw=1.5, ms=3, label=f"Experiment {g[-2:]}")
        ax.set_xscale("log"); ax.set_xticks([X0, 100, 1000, 10000, 25000]); ax.set_xticklabels(["0", "100", "1k", "10k", "25k"])
        ax.minorticks_off(); ax.set_title(ttl); ax.set_xlabel("Calibration shots from the drifted experiment")
    axes[0].set_ylabel("LER / fully recalibrated LER"); axes[0].legend(loc="upper right")
    fig.tight_layout(w_pad=1.2)
    for a, l in zip(axes, "ab"):
        letter(a, l, dx=-0.14)
    fig.savefig(out); plt.close(fig)


def fig7(R, out):
    def tab(name):
        e = _eps(pd.read_csv(os.path.join(R, "hardware", name))).set_index(["patch", "group"])
        e = e.div(e["adaptive_recal"], axis=0).reset_index(); e["distance"] = e.patch.str[1].astype(int)
        return e
    A = [("si1000", "MWPM, SI1000 prior"), ("adaptive_recal", "MWPM, calibrated (ours)"),
         ("si1000_corr", "Correlated MWPM, SI1000"), ("adaptive_corr_recal", "Correlated MWPM, calibrated (ours)"),
         ("google:correlated_matching_decoder_with_rl_optimized_prior", "Correlated matching, RL prior"),
         ("google:harmony_decoder_with_rl_optimized_prior", "Harmony (101 matchers), RL prior")]
    B = A[:4] + [("google:tesseract_decoder_with_frequency_calibrated_prior", "Tesseract, calibrated prior"),
                 ("google:alphaqubit2_decoder", "AlphaQubit 2 (neural network)")]
    DC = {3: "#E69F00", 5: "#7F3C8D", 7: "#0072B2"}
    DMK = {3: "o", 5: "s", 7: "^"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True)
    for ax, t, dec, ttl, ds in ((axes[0], tab("willow_set1_v2.csv"), A, "Willow set 1 (drift over 15 h)", (3, 5)),
                                (axes[1], tab("rl_control.csv"), B, "RL-control set", (5, 7))):
        ax.axvline(1.0, color="0.3", lw=0.6, ls=(0, (3, 2)))
        for i, (k, _) in enumerate(dec):
            y = len(dec) - 1 - i
            for j, d in enumerate(ds):
                v = t[t.distance == d][k]; off = (0.5 - j) * 0.28
                ax.plot([v.min(), v.max()], [y + off] * 2, color=DC[d], lw=1.0); ax.plot(v.mean(), y + off, DMK[d], color=DC[d], ms=4)
        ax.set_yticks(range(len(dec))); ax.set_yticklabels([n for _, n in dec][::-1])
        ax.set_title(ttl); ax.set_xlabel("Error per cycle / calibrated MWPM"); ax.margins(y=0.06)
    fig.legend([Line2D([], [], color=DC[d], marker=DMK[d], ms=4, lw=1.0) for d in (3, 5, 7)], ["d = 3", "d = 5", "d = 7"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.5)
    for a, l in zip(axes, "ab"):
        letter(a, l, dx=-0.75, dy=1.03)
    fig.savefig(out); plt.close(fig)


def fig8(R, out):
    b = pd.read_csv(os.path.join(R, "hardware/willow_set1_v2.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, noise, ttl in ((axes[0], "fixed", "GNN trained at the device noise level"),
                           (axes[1], "range", "GNN trained over a noise range")):
        # prefer the re-scored 60-epoch run with per-shot predictions ("_long_v2", same models as the paired
        # tests), then the 60-epoch run ("_long"), then the 20-epoch run
        f = next((c for c in (os.path.join(R, f"hardware/willow_gnn_d3_at_q5_5_r10_{noise}{suf}.csv")
                              for suf in ("_long_v2", "_long", "")) if os.path.exists(c)), "")
        if not f:
            ax.set_title(ttl + " (no data)"); continue
        g = pd.read_csv(f)
        c = b[b.patch.isin(g.patch.unique()) & b.rounds.isin(g.rounds.unique()) & b.basis.isin(g.basis.unique())]
        p = pd.concat([g, c]).pivot_table(index="group", columns="decoder", values="ler", aggfunc="mean")
        rr = p.div(p["adaptive_recal"], axis=0); s = rr.index.str[-2:].astype(int)
        ax.axvspan(*EVENT, color="0.92", lw=0, zorder=0); ax.axhline(1.0, color="0.3", lw=0.6, ls=(0, (3, 2)))
        for k, lab, col, ls, mk in ((f"gnn_sim_{noise}", "GNN, simulation only", "#B0B0B0", "-", "^"),
                                    (f"gnn_ft_frozen_{noise}", "GNN, fine-tuned once (experiment 05)", "#D55E00", "-", "o"),
                                    (f"gnn_ft_recal_{noise}", "GNN, re-fine-tuned on each experiment", "#D55E00", (0, (3, 1.5)), "v"),
                                    ("adaptive_frozen", "MWPM, calibrated once (experiment 05)", "#0072B2", "-", "s"),
                                    ("adaptive_corr_recal", "Correlated MWPM, recalibrated on each experiment", "#009E73", "-", "D")):
            ax.plot(s, rr[k], color=col, ls=ls, marker=mk, ms=2.5, lw=1.3, label=lab)
        ax.set_title(ttl); ax.set_xticks([5, 8, 11, 14, 17, 20]); ax.set_xlabel("Experiment (time order)"); ax.margins(x=0.03)
    axes[0].set_ylabel("LER / recalibrated MWPM")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h + [Line2D([], [], color="0.3", lw=0.6, ls=(0, (3, 2)))], l + ["MWPM, recalibrated on each experiment"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), handlelength=2.0)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.2)
    for a, lt in zip(axes, "ab"):
        letter(a, lt, dx=-0.14)
    fig.savefig(out); plt.close(fig)


def figS1(R, out):
    """Architecture check: the single-level vs noise-range comparison of Fig. 2 for the transformer decoder
    (dashed) next to the GNN (solid), LER / oracle MWPM against drift size, mean +- sd over seeds."""
    S = pd.read_csv(os.path.join(R, "si1000/curves/structured/d3_seeds_summary.csv"))
    n = S.groupby("model").n.max()
    M = [("frozen_mwpm", "#6E6E6E", "-", "MWPM, frozen"),
         ("fixed", "#56B4E9", "-", f"GNN, single noise level ({n.get('fixed', 0)} runs)"),
         ("range", "#D55E00", "-", f"GNN, noise-range training ({n.get('range', 0)} runs)"),
         ("tfm_fixed", "#56B4E9", (0, (3, 1.5)), f"Transformer, single noise level ({n.get('tfm_fixed', 0)} runs)"),
         ("tfm_range", "#D55E00", (0, (3, 1.5)), f"Transformer, noise-range training ({n.get('tfm_range', 0)} runs)")]
    T = {"d0_global": "Global scaling", "d1_readout": "Readout", "d2_hotspot": "Defective qubit", "d3_bias": "Z bias",
         "d4_gradient": "Spatial gradient", "d5_intra_run": "Within-run ramp", "d6_correlated": "New crosstalk"}
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.0), sharey=True)
    axes = axes.ravel()
    for ax, dr in zip(axes, T):
        g = S[S.drift == dr]
        if dr == "d0_global":
            g = g[g.level >= 1.0]
        ax.axhline(1.0, color="0.3", lw=0.6, ls=(0, (3, 2)))
        for m, c, ls, _ in M:
            t = g[g.model == m].sort_values("level")
            if t.empty:
                continue
            ax.errorbar(t["shift"], t.vs_oracle_mean, yerr=None if m == "frozen_mwpm" else t.vs_oracle_sd.fillna(0),
                        fmt=MODEL_M[m], ls=ls, color=c, ms=2.5, lw=1.1, elinewidth=0.7, capsize=1.3,
                        mfc="white" if m.startswith("tfm") else c)
        ax.set_title(T[dr]); ax.margins(x=0.05)
    for ax in axes[[0, 4]]:
        ax.set_ylabel("LER / oracle MWPM")
    fig.supxlabel("Matching-weight shift", fontsize=9, y=0.01)
    axes[7].axis("off")
    h = [Line2D([], [], color=c, ls=ls, marker=MODEL_M[m], ms=3, lw=1.1, mfc="white" if m.startswith("tfm") else c)
         for m, c, ls, _ in M] + [Line2D([], [], color="0.3", lw=0.6, ls=(0, (3, 2)))]
    axes[7].legend(h, [l for *_, l in M] + ["MWPM with true noise"], loc="center left", handlelength=2.2,
                   borderaxespad=0)
    for ax, l in zip(axes[:7], "abcdefg"):
        letter(ax, l)
    fig.tight_layout(w_pad=0.6, h_pad=0.9)
    fig.savefig(out); plt.close(fig)


DRIFT_C = {"d0_global": "#000000", "d1_readout": "#0072B2", "d2_hotspot": "#D55E00", "d3_bias": "#E69F00",
           "d4_gradient": "#009E73", "d5_intra_run": "#56B4E9", "d6_correlated": "#CC79A7"}
DRIFT_M = {"d0_global": "o", "d1_readout": "s", "d2_hotspot": "^", "d3_bias": "v", "d4_gradient": "D",
           "d5_intra_run": "P", "d6_correlated": "X"}
DRIFT_LS = {"d0_global": "-", "d1_readout": (0, (4, 1.5)), "d2_hotspot": (0, (1, 1)), "d3_bias": (0, (4, 1, 1, 1)),
            "d4_gradient": (0, (2, 1)), "d5_intra_run": (0, (6, 2)), "d6_correlated": (0, (3, 1, 1, 1, 1, 1))}
DRIFT_T = {"d0_global": "Global scaling", "d1_readout": "Readout", "d2_hotspot": "Defective qubit", "d3_bias": "Z bias",
           "d4_gradient": "Spatial gradient", "d5_intra_run": "Within-run ramp", "d6_correlated": "New crosstalk"}


FIG1_LEVELS = {"d0_global": 3, "d1_readout": 5, "d2_hotspot": 10, "d3_bias": 10, "d4_gradient": 0.8,
               "d5_intra_run": 5, "d6_correlated": 1e-3}


def fig1(R, out):
    """(a-g) The seven drift types on the distance-3 patch at one illustrative level each, computed from the
    noise builders in src/circuits/noise_model.py (colour = factor on the drifted rate relative to the training
    device; D5 = factor per round; D6 = the correlated pairs). (h, i) Drift size of every level at d = 3 against
    d = 5 (from the recovery CSVs, which store each level's weight shift and KL divergence)."""
    import matplotlib.colors as mcolors
    from src.circuits.noise_model import NoiseSpec, make_drift_spec, qubit_roles, noiseless_circuit
    p, d = 1e-3, 3
    data, meas, coords = qubit_roles(noiseless_circuit(d, "z", 1))
    norm = mcolors.LogNorm(0.1, 10)        # symmetric in log around 1, so factors < 1 (gradient) show too
    cmap = plt.get_cmap("PuOr_r")
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.35], hspace=0.42)
    top = gs[0].subgridspec(1, 8, wspace=0.25, width_ratios=[1] * 7 + [0.12])
    bot = gs[1].subgridspec(1, 3, wspace=0.55, width_ratios=[1, 1, 0.9])
    UNIT = {"d0_global": "all rates ×{v:g}", "d1_readout": "readout ×{v:g}", "d2_hotspot": "1 qubit ×{v:g}",
            "d3_bias": "η = {v:g}", "d4_gradient": "±{v:g} across", "d5_intra_run": "ramp to ×{v:g}",
            "d6_correlated": "p_corr = {v:g}"}
    for i, dr in enumerate(DRIFT_C):
        ax = fig.add_subplot(top[i])
        v = FIG1_LEVELS[dr]
        spec = make_drift_spec(dr, p, d, v)
        base = NoiseSpec(p=p, model=spec.model)
        ax.set_title(DRIFT_T[dr].replace(" ", "\n", 1) if len(DRIFT_T[dr]) > 12 else DRIFT_T[dr], fontsize=7)
        ax.text(0.5, -0.55 if dr == "d5_intra_run" else -0.12, UNIT[dr].format(v=v), transform=ax.transAxes,
                ha="center", va="top", fontsize=7)
        letter(ax, "abcdefg"[i], dx=-0.32, dy=1.1)
        if dr == "d5_intra_run":
            R_ = 3 * d
            r = np.arange(R_)
            ax.bar(r + 1, [spec.time(k) for k in r], color=[cmap(norm(spec.time(k))) for k in r], width=0.8)
            ax.set_xticks([1, R_]); ax.set_yticks([1, v]); ax.set_xlabel("round", fontsize=7, labelpad=1)
            ax.tick_params(labelsize=7, length=2)
            ax.set_box_aspect(1)
            continue
        kind = "meas" if dr == "d1_readout" else "gate2"
        for q in data + meas:
            f = spec.rate(kind, q, 0) / base.rate(kind, q, 0)
            x, y = coords[q]
            ax.scatter([x], [-y], s=26 if q in data else 18, marker="o" if q in data else "s",
                       c=[cmap(norm(min(max(f, 0.1), 10)))], edgecolors="0.35", linewidths=0.4, zorder=3)
        for qa, qb, _ in spec.correlated:
            (xa, ya), (xb, yb) = coords[qa], coords[qb]
            ax.plot([xa, xb], [-ya, -yb], color="#CC79A7", lw=2.2, zorder=2, solid_capstyle="round")
        if dr == "d3_bias":
            ax.text(0.5, 0.5, "Z", transform=ax.transAxes, ha="center", va="center", fontsize=14,
                    color="#E69F00", fontweight="bold", alpha=0.85, zorder=4)
        ax.set_aspect("equal"); ax.axis("off"); ax.margins(0.12)
    cax = fig.add_subplot(top[7])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_ticks([0.1, 0.2, 0.5, 1, 2, 5, 10]); cb.set_ticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "≥10"])
    cb.ax.minorticks_off(); cb.ax.tick_params(labelsize=7, length=2)
    cb.set_label("rate factor", fontsize=7, labelpad=1)
    C = {k: pd.read_csv(os.path.join(R, f"si1000/curves/recovery/d{k}_recovery_cost.csv")) for k in (3, 5)}
    lv = {k: c.drop_duplicates(["drift", "level"])[["drift", "level", "weight_shift", "kl"]] for k, c in C.items()}
    m = lv[3].merge(lv[5], on=["drift", "level"], suffixes=("_3", "_5"))
    m = m[(m.weight_shift_3 > 0) | (m.weight_shift_5 > 0)]
    for j, (col, ttl, lab, log) in enumerate((("weight_shift", "Matching-weight shift", "shift", False),
                                              ("kl", "KL divergence", "KL", True))):
        ax = fig.add_subplot(bot[j])
        for dr, g in m.groupby("drift"):
            ax.plot(g[f"{col}_3"], g[f"{col}_5"], DRIFT_M[dr], color=DRIFT_C[dr], ms=3.2)
        lo = m[[f"{col}_3", f"{col}_5"]].min().min() if log else 0
        hi = m[[f"{col}_3", f"{col}_5"]].max().max() * (1.8 if log else 1.08)
        lo = lo / 1.5 if log else lo
        ax.plot([lo, hi], [lo, hi], color="0.4", lw=0.6, ls=(0, (3, 2)), zorder=0)
        if log:
            ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lo if log else 0, hi); ax.set_ylim(lo if log else 0, hi); ax.set_aspect("equal")
        ax.set_xlabel(f"{lab}, distance 3"); ax.set_ylabel(f"{lab}, distance 5"); ax.set_title(ttl)
        letter(ax, "hi"[j], dx=-0.3, dy=1.05)
    ax = fig.add_subplot(bot[2]); ax.axis("off")
    h = [Line2D([], [], color=DRIFT_C[k], marker=DRIFT_M[k], ls="none", ms=4) for k in DRIFT_C]
    h += [Line2D([], [], color="0.4", lw=0.6, ls=(0, (3, 2))), Line2D([], [], marker="o", ls="none", mfc="white",
          mec="0.35", ms=4), Line2D([], [], marker="s", ls="none", mfc="white", mec="0.35", ms=3.5)]
    ax.legend(h, [DRIFT_T[k] for k in DRIFT_C] + ["equal at d = 3 and 5", "data qubit (a-g)", "measure qubit (a-g)"],
              loc="center left", borderaxespad=0, handlelength=1.4)
    fig.savefig(out); plt.close(fig)


def fig3(R, out, n0=1000.0):
    """Recovery of adaptive MWPM. (a, b) LER / oracle MWPM against calibration shots N at the strongest level of
    every drift type that needs recalibration at d = 3 / d = 5 (median and min-max over the calibration repeats;
    the frozen decoder drawn at the left edge). (c) shots to close 90% of the frozen-to-oracle gap against drift
    size; open triangles at the top = gap not closed at the largest N. Prior strength n0 = 1e3."""
    D = "si1000/curves/recovery"
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    xf = 10 ** 1.3                       # x position of the frozen (N = 0) point
    for ax, d in zip(axes[:2], (3, 5)):
        cost = pd.read_csv(os.path.join(R, D, f"d{d}_recovery_cost.csv"))
        need = cost[(cost.n0 == n0) & cost.needs_recalibration]
        ax.axhline(1.0, color="0.3", lw=0.6, ls=(0, (3, 2)))
        for dr in DRIFT_C:
            sub = need[need.drift == dr]
            if sub.empty:
                continue
            lv = sub.level.max()
            r = pd.read_csv(os.path.join(R, D, f"d{d}_{dr}.csv"))
            r = r[(r.n0 == n0) & (r.level == lv)]
            q = r.groupby("N").ler_adaptive.agg(["median", "min", "max"]).div(r.ler_oracle.iloc[0])
            fz = r.ler_frozen.iloc[0] / r.ler_oracle.iloc[0]
            c = DRIFT_C[dr]
            ax.fill_between(q.index, q["min"], q["max"], color=c, alpha=0.18, lw=0)
            ax.plot(q.index, q["median"], marker=DRIFT_M[dr], ls=DRIFT_LS[dr], color=c, ms=2.5, lw=1.2)
            ax.plot([xf], [fz], marker="o", mfc="white", mec=c, ms=3.5, ls="none")
            ax.plot([xf, q.index.min()], [fz, q["median"].iloc[0]], color=c, lw=0.6, ls=(0, (1, 1.5)))
        ax.set_xscale("log")
        ax.set_xticks([xf, 1e2, 1e3, 1e4, 1e5, 1e6])
        ax.set_xticklabels(["0", "10²", "10³", "10⁴", "10⁵", "10⁶"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("Calibration shots N")
        ax.set_title(f"Distance {d}, strongest level")
    axes[0].set_ylabel("LER / oracle MWPM")
    ax = axes[2]
    top = 0
    for d, mk in ((3, "o"), (5, "s")):
        cost = pd.read_csv(os.path.join(R, D, f"d{d}_recovery_cost.csv"))
        c = cost[(cost.n0 == n0) & cost.needs_recalibration]
        ok = c[c.shots_to_90pct.notna()]
        top = max(top, ok.shots_to_90pct.max())
        for dr, g in ok.groupby("drift"):
            ax.plot(g.weight_shift, g.shots_to_90pct, marker=mk, ls=DRIFT_LS[dr], color=DRIFT_C[dr], ms=3.5, lw=0.8,
                    mfc=DRIFT_C[dr] if d == 3 else "white")
    ytop = 10 ** np.ceil(np.log10(top) + 0.3)
    for d, mk in ((3, "o"), (5, "s")):
        cost = pd.read_csv(os.path.join(R, D, f"d{d}_recovery_cost.csv"))
        cen = cost[(cost.n0 == n0) & cost.needs_recalibration & (cost.censored == "above")]
        for dr, g in cen.groupby("drift"):
            ax.plot(g.weight_shift, [ytop] * len(g), marker="^", ls="none", color=DRIFT_C[dr], ms=3.5,
                    mfc=DRIFT_C[dr] if d == 3 else "white")
    ax.axhline(ytop / 10 ** 0.15, color="0.75", lw=0.5)
    ax.text(0.99, ytop * 0.62, "not closed by 10⁶ shots", transform=ax.get_yaxis_transform(), ha="right",
            va="top", fontsize=7, color="0.35")
    ax.set_yscale("log"); ax.set_ylim(None, ytop * 1.6)
    ax.set_xlabel("Matching-weight shift"); ax.set_ylabel("Shots for 90% recovery")
    ax.set_title("Recovery cost")
    costs = [pd.read_csv(os.path.join(R, D, f"d{d}_recovery_cost.csv")) for d in (3, 5)]
    ks = [k for k in DRIFT_C if any(((c.n0 == n0) & c.needs_recalibration & (c.drift == k)).any() for c in costs)]
    h = [Line2D([], [], color=DRIFT_C[k], lw=1.2, marker=DRIFT_M[k], ls=DRIFT_LS[k], ms=3) for k in ks]
    h += [Line2D([], [], color="0.3", marker="o", ls="none", ms=3.5), Line2D([], [], color="0.3", marker="s",
          mfc="white", ls="none", ms=3.5), Line2D([], [], color="0.3", marker="o", mfc="white", ls="none", ms=3.5),
          Line2D([], [], color="0.3", lw=0.6, ls=(0, (3, 2)))]
    fig.legend(h, [DRIFT_T[k] for k in ks] + ["d = 3 (panel c)", "d = 5 (panel c)", "Frozen MWPM (N = 0)",
               "MWPM with true noise"], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02),
               handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.6)
    for a, lt in zip(axes, "abc"):
        letter(a, lt, dx=-0.2 if lt != "c" else -0.3)
    fig.savefig(out); plt.close(fig)


def fig4(R, out, N_adapt=10000, n0=1000.0):
    """How much calibration information each decoder can use (d = 3): LER / oracle MWPM against drift size for
    frozen MWPM, adaptive MWPM recalibrated from N_adapt shots (median over calibration sets), the range-trained
    GNN and the noise-conditioned GNN given training-device, estimated (calibration probe, largest N) or true edge
    features. GNN points: mean over training runs, error bars = sd over runs (often smaller than the marker)."""
    S = pd.read_csv(os.path.join(R, "si1000/curves/structured/d3_seeds_summary.csv"))
    P = os.path.join(R, "si1000/curves/calibration_probe")
    drifts = ("d1_readout", "d2_hotspot", "d0_global", "d6_correlated")
    n = S.groupby("model").n.max()
    G = "#009E73"
    # (key, colour, linestyle, marker, filled, linewidth, zorder)
    STY = {"frozen": ("#6E6E6E", "-", "s", True, 1.1, 2), "recal": ("#0072B2", "-", "P", True, 1.1, 2),
           "range": ("#D55E00", "-", "o", True, 2.6, 1), "cond": (G, (0, (4, 2)), "D", False, 1.1, 4),
           "probe": (G, (0, (1, 1.2)), "^", False, 1.1, 4), "cond_oraclefeats": (G, "-", "D", True, 1.4, 5)}

    def draw(ax, x, y, k, yerr=None):
        c, ls, mk, fill, lw, z = STY[k]
        kw = dict(color=c, ls=ls, marker=mk, ms=3.2, lw=lw, zorder=z, mfc=c if fill else "white", mew=0.9)
        if k == "range":
            kw.update(alpha=0.45, ms=4.5)
        if yerr is None:
            ax.plot(x, y, **kw)
        else:
            ax.errorbar(x, y, yerr=yerr, elinewidth=0.7, capsize=1.3, **kw)

    probe_n = {}
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.9), sharey=True)
    for ax, dr in zip(axes, drifts):
        g = S[S.drift == dr]
        if dr == "d0_global":
            g = g[g.level >= 1.0]
        ax.axhline(1.0, color="0.3", lw=0.6, ls=(0, (3, 2)), zorder=0)
        s = g[g.model == "frozen_mwpm"].sort_values("level")
        draw(ax, s["shift"], s.vs_oracle_mean, "frozen")
        r = pd.read_csv(os.path.join(R, f"si1000/curves/recovery/d3_{dr}.csv"))
        r = r[(r.n0 == n0) & (r.N == N_adapt)]
        if dr == "d0_global":
            r = r[r.level >= 1.0]
        a = r.groupby(["level", "weight_shift"]).agg(med=("ler_adaptive", "median"), orc=("ler_oracle", "first"))
        a = a.reset_index().sort_values("level")
        draw(ax, a.weight_shift, a.med / a.orc, "recal")
        for m in ("range", "cond", "cond_oraclefeats"):
            s = g[g.model == m].sort_values("level")
            draw(ax, s["shift"], s.vs_oracle_mean, m, yerr=None if m == "range" else s.vs_oracle_sd.fillna(0))
        files = sorted(f for f in (os.listdir(P) if os.path.isdir(P) else [])
                       if f.startswith(f"d3_{dr}_cond") and f.endswith(".csv") and not f.endswith("_curve.csv"))
        if files:
            pr = pd.concat([pd.read_csv(os.path.join(P, f)).assign(src=f) for f in files])
            pr = pr[(pr.decoder == "gnn_adaptive") & (pr.N == pr.N.max())]
            if dr == "d0_global":
                pr = pr[pr.level >= 1.0]
            q = pr.groupby(["level", "weight_shift"]).ratio_vs_oracle.agg(["mean", "std"]).reset_index()
            draw(ax, q.weight_shift, q["mean"], "probe", yerr=q["std"].fillna(0))
            probe_n[dr] = (len(files), int(pr.N.max()))
        ax.set_title(DRIFT_T[dr]); ax.set_xlabel("Matching-weight shift"); ax.margins(x=0.05)
    axes[0].set_ylabel("LER / oracle MWPM")

    def hd(k):
        c, ls, mk, fill, lw, _ = STY[k]
        return Line2D([], [], color=c, ls=ls, marker=mk, ms=4.5 if k == "range" else 3.2, lw=lw,
                      mfc=c if fill else "white", mew=0.9, alpha=0.45 if k == "range" else 1)
    h = [hd("frozen"), hd("recal"), Line2D([], [], color="0.3", lw=0.6, ls=(0, (3, 2))), hd("range"), hd("cond")]
    labs = ["MWPM, frozen", f"MWPM, recalibrated from {N_adapt:,} shots", "MWPM with true noise (oracle)",
            f"GNN, noise-range training ({n.get('range', 0)} runs)",
            f"Conditioned GNN, training-device features ({n.get('cond', 0)} runs)"]
    if probe_n:
        k, Np = next(iter(probe_n.values()))
        h.append(hd("probe")); labs.append(f"Conditioned GNN, features from {Np:,} shots ({k} runs)")
    h.append(hd("cond_oraclefeats")); labs.append(f"Conditioned GNN, true features ({n.get('cond_oraclefeats', 0)} runs)")
    fig.legend(h, labs, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01), handlelength=2.6, columnspacing=2.0)
    fig.tight_layout(rect=(0, 0.25, 1, 1), w_pad=0.8)
    for a_, lt in zip(axes, "abcd"):
        letter(a_, lt, dx=-0.2 if lt == "a" else -0.1)
    fig.savefig(out); plt.close(fig)


FIGS = {"fig1": ("fig1_drift_taxonomy.png", fig1), "fig2":("fig2_sim_drift_types.png", fig2), "figS2": ("figS2_d5_drift_types.png", figS2),
        "fig3": ("fig3_sim_recovery.png", fig3),
        "fig4": ("fig4_calibration_information.png", fig4), "fig5": ("fig5_hardware_drift.png", fig5),
        "fig6": ("fig6_hardware_recovery.png", fig6), "fig7": ("fig7_hardware_decoder_ranking.png", fig7),
        "fig8": ("fig8_hardware_gnn_finetune.png", fig8), "figS1": ("figS1_transformer_check.png", figS1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--only", nargs="+", default=None, choices=list(FIGS))
    args = ap.parse_args()
    od = args.out_dir or os.path.join(args.results, "figures", "paper")
    os.makedirs(od, exist_ok=True)
    for k in args.only or FIGS:
        name, fn = FIGS[k]
        try:
            fn(args.results, os.path.join(od, name)); print(f"  {name}")
        except FileNotFoundError as e:
            print(f"  {name}: skipped, missing {e.filename}")
    print(f"saved -> {od}")


if __name__ == "__main__":
    main()
