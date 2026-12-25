#!/usr/bin/env python3
"""
scripts/paper_numbers.py

Every number the paper quotes, computed from the experiment result files -- never typed by hand.
Writes results/paper/numbers.csv with one row per number:

    key, value, description, source (file(s) read), filter (rows used / how it was computed)

Re-run after any new result; the paper text, tables and captions take their numbers from this file.
A section whose input files are missing is skipped with a note (and listed at the end).

    python scripts/paper_numbers.py                   # results/ in the repo
    python scripts/paper_numbers.py --results results --out results/paper/numbers.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROWS, MISSING = [], []
STRONGEST = {"d0_global": 7.0, "d1_readout": 10.0, "d2_hotspot": 50.0, "d3_bias": 100.0,
             "d4_gradient": 0.95, "d5_intra_run": 7.0, "d6_correlated": 0.005}
IDENTITY = {"d0_global": 1.0, "d1_readout": 1.0, "d2_hotspot": 1.0, "d3_bias": 0.5,
            "d4_gradient": 0.0, "d5_intra_run": 1.0, "d6_correlated": 0.0}
EVENT = ["sample_17", "sample_18", "sample_19"]
# Device-time conversion: Willow's error-correction cycle is 1.1 us (Google Quantum AI, "Quantum error correction below
# the surface code threshold", arXiv:2408.13687). Time = shots x rounds x cycle counts syndrome cycles only (no reset,
# readout overhead between shots or decoding), so every *_time*_s key is a lower bound on device time.
CYCLE_S = 1.1e-6


def sim_rounds(d):
    """Syndrome rounds per simulated shot: 3d (src/circuits/noise_model.py, build_noisy_circuit default)."""
    return 3 * d


def add(key, value, desc, source, filt):
    ROWS.append(dict(key=key, value=float(value) if value is not None else np.nan, description=desc,
                     source=source if isinstance(source, str) else ";".join(source), filter=filt))


def need(path):
    if not os.path.exists(path):
        MISSING.append(path)
        return False
    return True


def rel(p, root):
    return os.path.relpath(p, root).replace("\\", "/")


# ── simulated structured drift, seed statistics ─────────────────────
def sim_seeds(R):
    f = os.path.join(R, "si1000", "curves", "structured", "d3_seeds_summary.csv")
    if not need(f):
        return
    S = pd.read_csv(f)
    src = rel(f, R)
    for dr, lv_max in STRONGEST.items():
        for tag, lv in (("max", lv_max), ("none", IDENTITY[dr])):
            g = S[(S.drift == dr) & np.isclose(S.level, lv)]
            for _, r in g.iterrows():
                add(f"sim_d3.{dr}.{tag}.{r.model}.vs_oracle_mean", r.vs_oracle_mean,
                    f"d=3 {dr} level {lv}: {r.model} LER / oracle MWPM, mean over {int(r.n)} seed(s)/files", src,
                    f"drift={dr}, level={lv}, model={r.model}")
                if r.model not in ("frozen_mwpm", "frozen_dataset"):
                    add(f"sim_d3.{dr}.{tag}.{r.model}.vs_oracle_sd", r.vs_oracle_sd,
                        f"d=3 {dr} level {lv}: {r.model} seed standard deviation", src, f"drift={dr}, level={lv}, model={r.model}")
            m = g.set_index("model")
            if {"fixed", "range"} <= set(m.index):
                fx, rg = m.loc["fixed"], m.loc["range"]
                add(f"sim_d3.{dr}.{tag}.range_gain_vs_fixed", fx.vs_oracle_mean / rg.vs_oracle_mean - 1,
                    f"d=3 {dr} level {lv}: relative LER reduction of noise-range vs single-level GNN (fixed/range - 1)",
                    src, "computed from the two vs_oracle_mean rows")
                z = (fx.vs_oracle_mean - rg.vs_oracle_mean) / np.hypot(fx.vs_oracle_sd, rg.vs_oracle_sd)
                add(f"sim_d3.{dr}.{tag}.range_vs_fixed_z", z,
                    f"d=3 {dr} level {lv}: (fixed - range) in combined seed standard deviations", src,
                    "(mean_fixed - mean_range) / sqrt(sd_fixed^2 + sd_range^2)")
            if {"frozen_dataset", "fixed"} <= set(m.index):
                add(f"sim_d3.{dr}.{tag}.data_gain_fixed_vs_dataset", m.loc["frozen_dataset"].vs_oracle_mean / m.loc["fixed"].vs_oracle_mean - 1,
                    f"d=3 {dr} level {lv}: gain from unlimited streamed shots over the stored dataset (single noise level)",
                    src, "frozen_dataset/fixed - 1")
    # range-trained GNN vs frozen MWPM over every drift and level
    p = S.pivot_table(index=["drift", "level"], columns="model", values="vs_oracle_mean", observed=True)
    if {"range", "frozen_mwpm"} <= set(p.columns):
        win = (p["range"] < p["frozen_mwpm"])
        add("sim_d3.range_beats_frozen_mwpm.count", win.sum(), "drift/level points where the noise-range GNN (seed mean) "
            "has lower LER than frozen MWPM", src, "all drift types and levels")
        add("sim_d3.range_beats_frozen_mwpm.total", len(win), "drift/level points compared", src, "all drift types and levels")
        below = (p["range"] < 1.0)
        add("sim_d3.range_below_oracle.count", below.sum(), "points where the noise-range GNN beats oracle MWPM", src, "all")
        for (dr, lv), v in p.loc[~below, "range"].items():
            add(f"sim_d3.range_not_below_oracle.{dr}.{lv:g}", v, f"d=3 {dr} level {lv:g}: noise-range GNN LER / oracle "
                "MWPM (one of the points where it does not beat oracle MWPM)", src, "model=range, vs_oracle_mean >= 1")
    # the same counts for the other learned models (single-level GNN, transformer architecture check)
    for mdl in ("fixed", "tfm_fixed", "tfm_range"):
        if {mdl, "frozen_mwpm"} <= set(p.columns):
            q = p[[mdl, "frozen_mwpm"]].dropna()
            add(f"sim_d3.{mdl}_beats_frozen_mwpm.count", (q[mdl] < q.frozen_mwpm).sum(), f"drift/level points where "
                f"{mdl} (seed mean) has lower LER than frozen MWPM", src, "all drift types and levels")
            add(f"sim_d3.{mdl}_beats_frozen_mwpm.total", len(q), "drift/level points compared", src, "all")
            add(f"sim_d3.{mdl}_below_oracle.count", (q[mdl] < 1.0).sum(), f"points where {mdl} beats oracle MWPM", src, "all")
    if {"tfm_range", "range"} <= set(p.columns):
        q = p[["tfm_range", "range"]].dropna()
        add("sim_d3.tfm_range_beats_range_gnn.count", (q.tfm_range < q["range"]).sum(), "drift/level points where the "
            "noise-range transformer has lower LER than the noise-range GNN (seed means)", src, "all")
        add("sim_d3.tfm_range_beats_range_gnn.total", len(q), "drift/level points compared", src, "all")
    for dr, lv_max in STRONGEST.items():
        g = S[(S.drift == dr) & np.isclose(S.level, lv_max)].set_index("model")
        if {"tfm_fixed", "tfm_range"} <= set(g.index):
            fx, rg = g.loc["tfm_fixed"], g.loc["tfm_range"]
            add(f"sim_d3.{dr}.max.tfm_range_gain_vs_fixed", fx.vs_oracle_mean / rg.vs_oracle_mean - 1,
                f"d=3 {dr} level {lv_max}: relative LER reduction of noise-range vs single-level transformer", src,
                "tfm_fixed/tfm_range - 1")
            add(f"sim_d3.{dr}.max.tfm_range_vs_fixed_z", (fx.vs_oracle_mean - rg.vs_oracle_mean) /
                np.hypot(fx.vs_oracle_sd, rg.vs_oracle_sd), f"d=3 {dr} level {lv_max}: (tfm_fixed - tfm_range) in "
                "combined seed standard deviations", src, "")
    sd = S[S.model.isin(["fixed", "range", "cond", "cond_oraclefeats"])].vs_oracle_sd
    add("sim_d3.seed_sd.median", sd.median(), "median seed standard deviation over all GNN models, drifts, levels", src, "models fixed/range/cond/cond_oraclefeats")
    add("sim_d3.seed_sd.max", sd.max(), "largest seed standard deviation", src, "same")


# ── simulated recovery cost ───────────────────────────────────────────────
def sim_recovery(R):
    for d in (3, 5):
        f = os.path.join(R, "si1000", "curves", "recovery", f"d{d}_recovery_cost.csv")
        if not need(f):
            continue
        df, src = pd.read_csv(f), rel(f, R)
        for (dr, n0), g in df.groupby(["drift", "n0"]):
            s = g.shots_to_90pct.dropna()
            if len(s):
                add(f"sim_recovery.d{d}.{dr}.n0_{int(n0)}.shots90_min", s.min(), f"d={d} {dr}, n0={n0:g}: fewest shots to close 90% of the frozen-oracle gap (over levels)", src, f"drift={dr}, n0={n0:g}, levels with a finite value")
                add(f"sim_recovery.d{d}.{dr}.n0_{int(n0)}.shots90_max", s.max(), f"d={d} {dr}, n0={n0:g}: most shots (over levels)", src, f"drift={dr}, n0={n0:g}")
                for b, v in (("min", s.min()), ("max", s.max())):
                    add(f"sim_recovery.d{d}.{dr}.n0_{int(n0)}.time90_{b}_s", v * sim_rounds(d) * CYCLE_S,
                        f"d={d} {dr}, n0={n0:g}: shots90_{b} as Willow device time, shots x {sim_rounds(d)} rounds x "
                        "1.1 us (syndrome cycles only: a lower bound)", src, f"drift={dr}, n0={n0:g}")
            add(f"sim_recovery.d{d}.{dr}.n0_{int(n0)}.levels_needing_recal", g.needs_recalibration.astype(bool).sum(),
                f"d={d} {dr}, n0={n0:g}: levels whose frozen-to-ceiling gap needs recalibration", src, f"drift={dr}, n0={n0:g}")
            need_g = g[g.needs_recalibration.astype(bool)]
            add(f"sim_recovery.d{d}.{dr}.n0_{int(n0)}.levels_censored_above", (need_g.censored == "above").sum(),
                f"d={d} {dr}, n0={n0:g}: levels needing recalibration whose gap is not closed at the largest N", src,
                f"drift={dr}, n0={n0:g}, needs_recalibration, censored == 'above'")
            add(f"sim_recovery.d{d}.{dr}.n0_{int(n0)}.harm_max", g.harm.max(),
                f"d={d} {dr}, n0={n0:g}: largest increase of adaptive over frozen LER at any N (median over repeats; "
                "0 = recalibration never hurt)", src, f"drift={dr}, n0={n0:g}, max over levels of 'harm'")


# ── calibration probe (conditioned GNN with estimated features) ──────────
def sim_probe(R):
    files = sorted(f for f in glob.glob(os.path.join(R, "si1000", "curves", "calibration_probe", "d3_*_cond*.csv"))
                   if not f.endswith("_curve.csv"))       # the calibration-shot curve (probe_curve) has its own keys
    if not files:
        MISSING.append(os.path.join(R, "si1000/curves/calibration_probe/d3_<drift>_cond*.csv (rerun probe with tag in the file name)"))
        return
    df = pd.concat([pd.read_csv(f).assign(_src=rel(f, R)) for f in files])
    for (dr, src), g in df.groupby(["drift", "_src"]):
        lv = STRONGEST.get(dr)
        g = g[np.isclose(g.level, lv)]
        for _, r in g.iterrows():
            add(f"probe_d3.{dr}.{os.path.basename(src)[:-4]}.{r.decoder}.N{int(r.N)}", r.ratio_vs_oracle,
                f"d=3 {dr} level {lv}: {r.decoder} with N={int(r.N)} calibration shots, LER / oracle MWPM", src,
                f"level={lv}, decoder={r.decoder}, N={int(r.N)}")
    # seed statistics over the conditioned models (cond = seed 0, cond_s1..s3), as quoted in the text
    for dr, g in df.groupby("drift"):
        lv = STRONGEST.get(dr)
        g = g[np.isclose(g.level, lv)]
        srcs = sorted(g._src.unique())
        for (dec, N), t in g.groupby(["decoder", "N"]):
            add(f"probe_d3.{dr}.seeds.{dec}.N{int(N)}.mean", t.ratio_vs_oracle.mean(),
                f"d=3 {dr} level {lv}: {dec}, N={int(N)}, LER / oracle MWPM, mean over {len(t)} conditioned models",
                srcs, f"level={lv}, decoder={dec}, N={int(N)}")
            add(f"probe_d3.{dr}.seeds.{dec}.N{int(N)}.sd", t.ratio_vs_oracle.std(ddof=1),
                f"same, sample standard deviation over {len(t)} models", srcs, f"level={lv}, decoder={dec}, N={int(N)}")


# ── d=5 GNN vs matching on the same test shots ────────────────────────────────────────────────────────
def d5_diag(R):
    """d=5 GNN vs matching on the same 10^6 test shots per basis (keys d5_diag_long.*).
    NaN entries (an empty bin) are skipped."""
    import math
    for tag in ("long",):
        f = os.path.join(R, "si1000", "diagnostics", f"gnn_vs_matching_d5{('_' + tag) if tag else ''}.json")
        if not need(f):
            continue
        js, src = json.load(open(f)), rel(f, R)
        root = f"d5_diag{('_' + tag) if tag else ''}"

        def walk(o, pre):
            if isinstance(o, dict):
                for k, v in o.items():
                    walk(v, f"{pre}.{k}" if pre else str(k))
            elif isinstance(o, (int, float)) and not isinstance(o, bool) and not (isinstance(o, float) and math.isnan(o)):
                add(f"{root}.{pre}", o, f"d=5 GNN{(' (' + tag + ')') if tag else ''} vs matching diagnostic: {pre}", src, "value as stored in the JSON")
        walk(js, "")
        L = js["ler_combined"]
        for ref in ("mwpm", "corr_mwpm"):
            add(f"{root}.gnn_over_{ref}", L["gnn"] / L[ref],
                f"d=5 GNN{(' (' + tag + ')') if tag else ''} combined LER / {ref} combined LER, same test shots", src, "ler_combined")


# ── calibration-shot curve: conditioned GNN vs adaptive MWPM at N = 1e2..1e5 shots ──
def probe_curve(R):
    """Conditioned GNN given a noise estimate from N calibration shots vs adaptive MWPM from the same N, at the
    strongest level of each drift type (files d3_<drift>_cond[_sK]_curve.csv, one per conditioned model).
    gap closed = (frozen - with N) / (frozen - ceiling); ceiling = the GNN with the true noise (gnn_oracle_feats) for the
    GNN and oracle MWPM (= 1) for matching. shots90_grid = smallest N in the grid whose seed-mean gap closed is >= 0.9
    (not interpolated); it is only computed when the decoder's own gap exceeds 0.03."""
    files = sorted(glob.glob(os.path.join(R, "si1000", "curves", "calibration_probe", "d3_*_cond*_curve.csv")))
    if not files:
        MISSING.append(os.path.join(R, "si1000/curves/calibration_probe/d3_<drift>_cond*_curve.csv"))
        return
    df = pd.concat([pd.read_csv(f).assign(_src=rel(f, R)) for f in files])
    for dr, g in df.groupby("drift"):
        lv = STRONGEST.get(dr)
        g = g[np.isclose(g.level, lv)]
        srcs = sorted(g._src.unique())
        n_models = len(srcs)
        for (dec, N), t in g.groupby(["decoder", "N"]):
            add(f"probe_curve_d3.{dr}.{dec}.N{int(N)}.mean", t.ratio_vs_oracle.mean(),
                f"d=3 {dr} level {lv}: {dec}, N={int(N)} calibration shots, LER / oracle MWPM, mean over {n_models} conditioned models",
                srcs, f"level={lv}, decoder={dec}, N={int(N)}")
            if t.ratio_vs_oracle.nunique() > 1:
                add(f"probe_curve_d3.{dr}.{dec}.N{int(N)}.sd", t.ratio_vs_oracle.std(ddof=1),
                    f"same, sample standard deviation over {n_models} models", srcs, f"level={lv}, decoder={dec}, N={int(N)}")
        m = g.groupby(["decoder", "N"]).ratio_vs_oracle.mean()
        grid = sorted(int(N) for N in g[g.decoder == "gnn_adaptive"].N.unique())
        for who, adaptive, frozen, ceil in (("gnn", "gnn_adaptive", m[("gnn_frozen", 0)], m[("gnn_oracle_feats", 0)]),
                                            ("mwpm", "mwpm_adaptive", m[("mwpm_frozen", 0)], 1.0)):
            gap = frozen - ceil
            add(f"probe_curve_d3.{dr}.{who}_gap", gap, f"d=3 {dr} level {lv}: {who} LER/oracle-MWPM with no new data minus "
                f"its ceiling ({'GNN with the true noise' if who == 'gnn' else 'oracle MWPM = 1'}), seed means", srcs, "")
            if gap <= 0.03:
                continue
            closed = {N: (frozen - m[(adaptive, N)]) / gap for N in grid}
            for N, c in closed.items():
                add(f"probe_curve_d3.{dr}.{who}_closed.N{N}", c, f"d=3 {dr} level {lv}: fraction of the {who} gap closed "
                    f"with N={N} calibration shots, seed means", srcs, "(frozen - adaptive_N) / (frozen - ceiling)")
            hit = [N for N in grid if closed[N] >= 0.9]
            add(f"probe_curve_d3.{dr}.{who}_shots90_grid", hit[0] if hit else np.nan, f"d=3 {dr} level {lv}: smallest N in "
                f"{grid} with >= 90% of the {who} gap closed (NaN: not reached)", srcs, "grid value, not interpolated")
            add(f"probe_curve_d3.{dr}.{who}_time90_grid_s", hit[0] * sim_rounds(3) * CYCLE_S if hit else np.nan,
                f"d=3 {dr} level {lv}: {who}_shots90_grid as Willow device time, shots x {sim_rounds(3)} rounds x 1.1 us "
                "(syndrome cycles only: a lower bound)", srcs, "grid value, not interpolated")


# ── d=5 drift sweeps of the d=5 GNNs ──────────────────────────────────────────
D5_TAGS = ("long", "range_long", "cond_long", "cond_long_oraclefeats", "range_long_s1", "range_long_s2", "range8_long")
D5_RANGE_SEEDS = ("range_long", "range_long_s1", "range_long_s2")   # independent training runs of the noise-range GNN   # files d5_<drift>_<tag>.csv


def sim_d5(R):
    """d=5 structured-drift sweeps, one file per drift type and model tag, read by exact file name (so that one tag
    never picks up another's files). Frozen MWPM comes from the first tag present; it is identical across tags
    because every sweep scores the same test shots."""
    have_frozen = False
    for tag in D5_TAGS:
        files = {dr: os.path.join(R, "si1000", "curves", "structured", f"d5_{dr}_{tag}.csv") for dr in STRONGEST}
        files = {dr: f for dr, f in files.items() if os.path.exists(f)}
        if not files:
            continue
        df = pd.concat([pd.read_csv(f).assign(_src=rel(f, R)) for f in files.values()])
        srcs = sorted(df._src.unique())
        name = f"gnn_{tag}"
        for dr, lv_max in STRONGEST.items():
            for lab, lv in (("max", lv_max), ("none", IDENTITY[dr])):
                g = df[(df.drift == dr) & np.isclose(df.level, lv)].set_index("decoder")
                pairs = [("gnn", name)] + ([] if have_frozen else [("mwpm", "frozen_mwpm")])
                for dec, nm in pairs:
                    if dec in g.index:
                        r = g.loc[dec]
                        add(f"sim_d5.{dr}.{lab}.{nm}.vs_oracle", r["ratio_vs_oracle"],
                            f"d=5 {dr} level {lv}: {nm} LER / oracle MWPM ({int(r['n_shots'])} test shots per basis)",
                            r["_src"], f"drift={dr}, level={lv}, decoder={dec}")
        have_frozen = True
        q = df.pivot_table(index=["drift", "level"], columns="decoder", values="ratio_vs_oracle", observed=True)[["gnn", "mwpm"]].dropna()
        add(f"sim_d5.{name}_beats_frozen_mwpm.count", (q.gnn < q.mwpm).sum(), f"d=5 drift/level points where the GNN ({tag}) "
            "has lower LER than frozen MWPM", srcs, "all drift types and levels")
        add(f"sim_d5.{name}_beats_frozen_mwpm.total", len(q), "d=5 drift/level points compared", srcs, "all")
        add(f"sim_d5.{name}_below_oracle.count", (q.gnn < 1.0).sum(), f"d=5 points where the GNN ({tag}) beats oracle MWPM", srcs, "all")
        # points where the GNN does not beat frozen MWPM, and whether the two 95% intervals (Wilson, combined LER,
        # from the sweep file) are separated there; separated intervals are a conservative test on the same shots
        c = df.pivot_table(index=["drift", "level"], columns="decoder",
                           values=["ler_combined", "ci_lower_combined", "ci_upper_combined"], observed=True).dropna()
        lose = c[("ler_combined", "gnn")] >= c[("ler_combined", "mwpm")]
        sep = lose & (c[("ci_lower_combined", "gnn")] > c[("ci_upper_combined", "mwpm")])
        for (dr, lv) in c.index[lose]:
            add(f"sim_d5.{name}_not_beating_frozen.{dr}.{lv:g}", q.loc[(dr, lv), "gnn"] / q.loc[(dr, lv), "mwpm"],
                f"d=5 {dr} level {lv:g}: GNN ({tag}) LER / frozen MWPM LER (a point where the GNN does not beat frozen "
                "MWPM)", srcs, "ler_gnn >= ler_frozen_mwpm")
            add(f"sim_d5.{name}_not_beating_frozen.{dr}.{lv:g}.ci_separated", bool(sep.loc[(dr, lv)]),
                f"d=5 {dr} level {lv:g}: 1 if the GNN ({tag}) and frozen-MWPM 95% intervals do not overlap",
                srcs, "ci_lower_gnn > ci_upper_frozen_mwpm")
        add(f"sim_d5.{name}_loses_ci_separated.count", sep.sum(), f"d=5 points where the GNN ({tag}) has higher LER "
            "than frozen MWPM and the 95% intervals do not overlap", srcs, "all drift types and levels")
        none = [r for dr in STRONGEST for r in [q.gnn.get((dr, IDENTITY[dr]))] if r is not None]
        add(f"sim_d5.{name}_none.vs_oracle_min", min(none), f"d=5 no-drift level: smallest GNN ({tag}) LER / oracle "
            "MWPM over the seven test sets", srcs, "identity level of each drift type")
        add(f"sim_d5.{name}_none.vs_oracle_max", max(none), f"d=5 no-drift level: largest GNN ({tag}) LER / oracle "
            "MWPM over the seven test sets", srcs, "identity level of each drift type")
    sim_d5_range_seeds(R)


def sim_d5_range_seeds(R):
    """Spread over the independent training runs of the d=5 noise-range GNN (D5_RANGE_SEEDS): how many drift points
    each run wins against frozen MWPM, how many clear losses it has, and its strongest-level ratio per drift type."""
    runs = {}
    for tag in D5_RANGE_SEEDS:
        files = [os.path.join(R, "si1000", "curves", "structured", f"d5_{dr}_{tag}.csv") for dr in STRONGEST]
        if all(os.path.exists(f) for f in files):
            runs[tag] = (pd.concat([pd.read_csv(f) for f in files]), [rel(f, R) for f in files])
    if len(runs) < 2:
        return
    srcs = sorted(s for _, ss in runs.values() for s in ss)
    wins, clear, strong = [], [], {dr: [] for dr in STRONGEST}
    for tag, (df, _) in runs.items():
        q = df.pivot_table(index=["drift", "level"], columns="decoder", values="ratio_vs_oracle", observed=True)[["gnn", "mwpm"]].dropna()
        wins.append((q.gnn < q.mwpm).sum())
        c = df.pivot_table(index=["drift", "level"], columns="decoder",
                           values=["ler_combined", "ci_lower_combined", "ci_upper_combined"], observed=True).dropna()
        clear.append(((c[("ler_combined", "gnn")] >= c[("ler_combined", "mwpm")])
                      & (c[("ci_lower_combined", "gnn")] > c[("ci_upper_combined", "mwpm")])).sum())
        for dr, lv in STRONGEST.items():
            strong[dr].append(q.gnn.get((dr, lv), np.nan))
    n = len(runs)
    add("sim_d5.range_seeds.n_runs", n, "d=5 noise-range GNN: independent training runs with all seven sweeps", srcs, ",".join(runs))
    for lab, v in (("beats_frozen_mwpm", wins), ("loses_ci_separated", clear)):
        for st, f in (("mean", np.mean), ("min", np.min), ("max", np.max)):
            add(f"sim_d5.range_seeds.{lab}.{st}", f(v), f"d=5 noise-range GNN over {n} training runs: {st} of the "
                f"per-run count ({lab}, of 42 drift points)", srcs, "all drift types and levels")
    for dr, v in strong.items():
        add(f"sim_d5.range_seeds.{dr}.max.vs_oracle_mean", np.nanmean(v), f"d=5 {dr} strongest level: noise-range GNN "
            f"LER / oracle MWPM, mean over {n} training runs", srcs, f"level={STRONGEST[dr]}")
        add(f"sim_d5.range_seeds.{dr}.max.vs_oracle_sd", np.nanstd(v, ddof=1), f"d=5 {dr} strongest level: same, "
            f"standard deviation over {n} training runs", srcs, f"level={STRONGEST[dr]}")


# ── hardware ──────────────────────────────────────────────────────────────
def hw_eps(df, rounds_min=10):
    from src.hardware.google_qec import fit_error_per_cycle
    rows = []
    for (grp, patch, basis, dec), t in df[df.rounds >= rounds_min].groupby(["group", "patch", "basis", "decoder"]):
        if t.rounds.nunique() >= 2:
            rows.append(dict(group=grp, patch=patch, decoder=dec, eps=fit_error_per_cycle(t.rounds, t.ler)[0]))
    e = pd.DataFrame(rows).groupby(["patch", "group", "decoder"]).eps.mean().unstack("decoder")
    return e


def hardware(R):
    H = os.path.join(R, "hardware")
    f = os.path.join(H, "willow_set1_v2.csv")
    if need(f):
        e = hw_eps(pd.read_csv(f))
        src = rel(f, R)
        for patch, t in e.groupby(level=0):
            t = t.droplevel(0)
            rr = t.div(t["adaptive_recal"], axis=0)
            for dec in rr.columns:
                add(f"hw_willow.{patch}.{dec}.ratio_mean", rr[dec].mean(), f"Willow {patch}: eps / eps[adaptive MWPM recalibrated], mean over 16 samples", src, "eps fitted over rounds>=10, mean of X and Z")
                add(f"hw_willow.{patch}.{dec}.ratio_event", rr.loc[[g for g in EVENT if g in rr.index], dec].mean(), f"Willow {patch}: same, mean over drift-event samples 17-19", src, "samples 17-19")
                if "sample_18" in rr.index:
                    add(f"hw_willow.{patch}.{dec}.ratio_s18", rr.loc["sample_18", dec], f"Willow {patch}: same, sample 18", src, "sample 18")
            for dec in ("si1000", "adaptive_recal"):
                if dec in t.columns:
                    add(f"hw_willow.{patch}.{dec}.eps_min", t[dec].min(), f"Willow {patch}: smallest eps over samples ({dec})", src, "eps per sample")
                    add(f"hw_willow.{patch}.{dec}.eps_max", t[dec].max(), f"Willow {patch}: largest eps over samples ({dec})", src, "eps per sample")
    f = os.path.join(H, "willow_set1_v2_shift.csv")
    if need(f):
        sh, src = pd.read_csv(f), rel(f, R)
        m = sh.groupby(["patch", "group"])[["weight_shift", "weight_shift_floor", "weight_shift_vs_si1000"]].mean()
        for patch, t in m.groupby(level=0):
            t = t.droplevel(0)
            quiet = [g for g in t.index if g not in EVENT + ["sample_20", "sample_05"]]
            add(f"hw_willow.{patch}.shift.quiet_max", t.loc[quiet, "weight_shift"].max(), f"Willow {patch}: largest weight shift vs sample 05 over samples 06-16", src, "mean over bases and rounds")
            add(f"hw_willow.{patch}.shift.event_max", t.loc[[g for g in EVENT + ['sample_20'] if g in t.index], "weight_shift"].max(), f"Willow {patch}: largest weight shift, samples 17-20", src, "mean over bases and rounds")
            add(f"hw_willow.{patch}.shift.floor_max", t.weight_shift_floor.max(), f"Willow {patch}: largest estimation-noise floor", src, "two halves of one sample")
            add(f"hw_willow.{patch}.shift.vs_si1000_min", t.weight_shift_vs_si1000.min(), f"Willow {patch}: smallest shift of device vs SI1000 prior", src, "")
            add(f"hw_willow.{patch}.shift.vs_si1000_max", t.weight_shift_vs_si1000.max(), f"Willow {patch}: largest shift of device vs SI1000 prior", src, "")
    f = os.path.join(H, "rl_control.csv")
    if need(f):
        e, src = hw_eps(pd.read_csv(f)), rel(f, R)
        rr = e.div(e["adaptive_recal"], axis=0).reset_index()
        rr["distance"] = rr.patch.str[1].astype(int)
        for d, t in rr.groupby("distance"):
            for dec in [c for c in t.columns if c not in ("patch", "group", "distance")]:
                add(f"hw_rl.d{d}.{dec}.ratio_mean", t[dec].mean(), f"RL-control d={d}: eps / eps[adaptive MWPM recalibrated], mean over patches and conditions", src, "eps fitted over rounds 10/50/90")
        if "adaptive_recal" in e.columns:
            a = e["adaptive_recal"].unstack("group")
            red = 1 - a["traditional_calibration_and_rl_fine_tuning"] / a["traditional_calibration"]
            for patch, v in red.items():
                add(f"hw_rl.{patch}.rl_finetune_eps_reduction", v, f"RL-control {patch}: relative eps reduction from RL fine-tuning (adaptive MWPM)", src, "1 - eps_RL/eps_traditional")
    f = os.path.join(H, "rl_control_hyperedge_share.csv")
    if need(f):
        hs, src = pd.read_csv(f), rel(f, R)
        add("hw_rl.tesseract_prior.hyperedge_share_min", hs.hyperedge_share.min(), "RL-control: smallest share of the frequency-calibrated Tesseract prior's probability in undecomposed hyperedges", src, "over patches, bases, rounds, conditions (scripts/dem_hyperedge_share.py)")
        add("hw_rl.tesseract_prior.hyperedge_share_max", hs.hyperedge_share.max(), "RL-control: largest share of the frequency-calibrated Tesseract prior's probability in undecomposed hyperedges", src, "over patches, bases, rounds, conditions (scripts/dem_hyperedge_share.py)")
    for n0, name in ((1e3, "willow_recovery.csv"), (1e4, "willow_recovery_n0_1e4.csv")):
        f = os.path.join(H, name)
        if not need(f):
            continue
        from run_hardware_recovery import shots_to_close
        df, src = pd.read_csv(f), rel(f, R)
        keys = ["group", "patch", "basis", "rounds"]
        m = df.groupby(keys + ["n_cal"]).ler.mean().reset_index()
        out = []
        for k, t in m.groupby(keys):
            t = t.sort_values("n_cal"); fr, fu = t.ler.iloc[0], t.ler.iloc[-1]
            nt = df.shots_test.iloc[0]
            sig = (fr - fu) / np.sqrt(2 * fu * (1 - fu) / nt)
            out.append(dict(patch=k[1], rounds=k[3], s90=shots_to_close(t.n_cal.values, t.ler.values) if sig >= 2 else np.nan,
                            worst_small=(t[(t.n_cal > 0) & (t.n_cal <= 3000)].ler / fr).max()))
        o = pd.DataFrame(out)
        for patch, t in o.groupby("patch"):
            add(f"hw_recovery.n0_{int(n0)}.{patch}.shots90_min", t.s90.min(), f"Willow {patch}, samples 17-19, n0={n0:g}: fewest shots to close 90% of the gap (gaps >= 2 s.e.)", src, "mean over reps")
            add(f"hw_recovery.n0_{int(n0)}.{patch}.shots90_max", t.s90.max(), f"same, most shots", src, "mean over reps")
            tt = t.s90 * t.rounds * CYCLE_S
            add(f"hw_recovery.n0_{int(n0)}.{patch}.time90_min_s", tt.min(), f"Willow {patch}, n0={n0:g}: shots to close 90% "
                "as device time, shots x rounds of that experiment x 1.1 us (syndrome cycles only: a lower bound)", src, "min over experiments")
            add(f"hw_recovery.n0_{int(n0)}.{patch}.time90_max_s", tt.max(), "same, largest", src, "max over experiments")
            add(f"hw_recovery.n0_{int(n0)}.{patch}.worst_vs_frozen_small_N", t.worst_small.max(), f"Willow {patch}, n0={n0:g}: worst LER relative to the frozen decoder with 100-3000 shots (>1 = recalibration hurt)", src, "LER(N)/LER(0)")


# ── drift alarm: does the weight shift (no extra shots) track the drift penalty? ──
def hw_alarm(R, n_perm=20000, ks=(1.5, 2.0, 3.0)):
    """Willow set 1, samples 06-20 against the calibration of sample_05. Penalty = eps[MWPM calibrated once on
    sample_05] / eps[MWPM recalibrated on the sample]; signal = weight shift of the sample's estimated edge probabilities
    relative to sample_05 (mean over bases and round counts). Spearman rank correlation with a one-sided permutation
    p-value (fixed seed). Alarm rule: recalibrate when the shift exceeds k x the estimation-noise floor; for each k we
    report how many samples it flags and how much of the total excess penalty (sum of max(penalty - 1, 0)) they hold.
    The k values are round multiples of the floor chosen after seeing the data, so the rule is descriptive."""
    H = os.path.join(R, "hardware")
    f, fs = os.path.join(H, "willow_set1_v2.csv"), os.path.join(H, "willow_set1_v2_shift.csv")
    if not (need(f) and need(fs)):
        return
    e = hw_eps(pd.read_csv(f))
    sh = pd.read_csv(fs).groupby(["patch", "group"])[["weight_shift", "weight_shift_floor"]].mean()
    src = [rel(f, R), rel(fs, R)]
    rank = lambda x: pd.Series(x).rank().values
    rng = np.random.default_rng(0)
    for patch in sorted(set(e.index.get_level_values(0)) & set(sh.index.get_level_values(0))):
        E, Z = e.loc[patch], sh.loc[patch]
        ref = Z.index[Z.weight_shift == 0]
        Z = Z.drop(ref).join(pd.DataFrame({"pen": E.adaptive_frozen / E.adaptive_recal,
                                           "pen_corr": E.adaptive_corr_frozen / E.adaptive_corr_recal})).dropna()
        for col, who in (("pen", "mwpm"), ("pen_corr", "corr_mwpm")):
            rx, ry = rank(Z.weight_shift), rank(Z[col])
            rho = np.corrcoef(rx, ry)[0, 1]
            perm = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
            add(f"hw_alarm.{patch}.{who}.spearman", rho, f"Willow {patch}: Spearman rank correlation between weight shift "
                f"and the drift penalty of {who} (eps frozen / eps recalibrated), {len(Z)} samples", src, "samples 06-20 vs sample_05")
            add(f"hw_alarm.{patch}.{who}.spearman_p", (perm >= rho).mean(), f"same, one-sided permutation p-value "
                f"({n_perm} permutations, seed 0)", src, "samples 06-20 vs sample_05")
        excess = (Z.pen - 1).clip(lower=0)
        for k in ks:
            flag = Z.weight_shift > k * Z.weight_shift_floor
            kk = f"k{k:g}".replace(".", "p")
            add(f"hw_alarm.{patch}.{kk}.n_flagged", flag.sum(), f"Willow {patch}: samples whose weight shift exceeds {k:g} x "
                f"the estimation-noise floor (of {len(Z)})", src, "alarm rule")
            add(f"hw_alarm.{patch}.{kk}.excess_captured", excess[flag].sum() / excess.sum(), f"Willow {patch}, alarm at "
                f"{k:g} x floor: fraction of the total excess MWPM drift penalty in flagged samples", src, "sum max(pen-1,0)")
            add(f"hw_alarm.{patch}.{kk}.max_missed_penalty", Z.pen[~flag].max() if (~flag).any() else np.nan,
                f"Willow {patch}, alarm at {k:g} x floor: largest MWPM drift penalty among unflagged samples", src, "eps ratio")


# ── learned decoder fine-tuned on hardware ───────────────────────────────
def hw_gnn(R):
    H = os.path.join(R, "hardware")
    base = os.path.join(H, "willow_set1_v2.csv")
    files = sorted(glob.glob(os.path.join(H, "willow_gnn_*_r*_*.csv")))
    files = [f for f in files if not f.endswith("_summary.csv")]
    if not files or not need(base):
        MISSING.append(os.path.join(H, "willow_gnn_*.csv"))
        return
    b = pd.read_csv(base)
    for f in files:
        g = pd.read_csv(f)
        c = b[b.patch.isin(g.patch.unique()) & b.rounds.isin(g.rounds.unique()) & b.basis.isin(g.basis.unique())]
        p = pd.concat([g, c]).pivot_table(index="group", columns="decoder", values="ler", aggfunc="mean")
        rr = p.div(p["adaptive_recal"], axis=0)
        src = [rel(f, R), rel(base, R)]
        tag = os.path.basename(f)[len("willow_gnn_"):-4]
        # standard error of a per-sample ratio (X/Z LER averaged; independent binomial errors, delta method;
        # conservative because both decoders are scored on the same shots)
        allr = pd.concat([g, c])
        allr = allr.assign(var=allr.ler * (1 - allr.ler) / allr.shots_test)
        v = allr.pivot_table(index="group", columns="decoder", values="var", aggfunc="sum") / 4.0
        se = np.sqrt(v.div(p ** 2).add(v["adaptive_recal"] / p["adaptive_recal"] ** 2, axis=0)) * rr
        for dec in [c for c in rr.columns if c.startswith("gnn_ft_frozen")]:
            add(f"hw_gnn.{tag}.{dec}.ratio_se_median", se[dec].median(), f"{tag}: median over samples of the standard "
                "error of one sample's ratio", src, "binomial s.e. of mean-of-bases LER, delta method, independent errors")
        for dec in [c for c in rr.columns if c.startswith("gnn_")] + ["adaptive_frozen", "si1000", "adaptive_corr_recal"]:
            add(f"hw_gnn.{tag}.{dec}.ratio_mean", rr[dec].mean(), f"{tag}: LER / adaptive MWPM recalibrated (same test shots), mean over samples", src, "mean of X and Z LER per sample")
            add(f"hw_gnn.{tag}.{dec}.ratio_event", rr.loc[EVENT, dec].mean(), f"{tag}: same, samples 17-19", src, "")
            for s in ("sample_18", "sample_19", "sample_20"):
                add(f"hw_gnn.{tag}.{dec}.ratio_{s[-2:]}", rr.loc[s, dec], f"{tag}: same, {s}", src, "")


def hw_noise_scale(R):
    """Noise scale applied to Google's SI1000 circuit for pre-training, as printed by run_hardware_finetune.py."""
    import re
    logs = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(R)), "logs", "*.out")))
    seen = {}
    for f in logs:
        for line in open(f, errors="ignore"):
            m = re.search(r"\[([XZ])\] real detection rate ([0-9.]+) -> SI1000 noise x([0-9.]+)", line)
            if m:
                seen[m.group(1)] = (float(m.group(3)), float(m.group(2)), os.path.relpath(f, os.path.dirname(os.path.abspath(R))).replace("\\", "/"))
    if not seen:
        MISSING.append("logs/*.out (run_hardware_finetune.py output) with 'SI1000 noise x' lines (hardware GNN noise scale)")
    for b, (s_, rate, src) in sorted(seen.items()):
        add(f"hw_gnn.noise_scale.{b}", s_, f"basis {b}: factor on every noise probability of Google's SI1000 circuit "
            "so that simulated detection rate matches sample_05", src, "run log line '[b] real detection rate ... -> SI1000 noise x...'")
        add(f"hw_gnn.det_rate_sample05.{b}", rate, f"basis {b}: real detection-event rate of sample_05 (d3_at_q5_5, r10)", src, "run log")


# ── paired tests on the same shots (scripts/paired_test_hardware.py) ──────
def hw_paired(R):
    files = sorted(glob.glob(os.path.join(R, "hardware", "paired_*.csv")))
    if not files:
        MISSING.append(os.path.join(R, "hardware/paired_<tag>.csv (run scripts/paired_test_hardware.py)"))
        return
    for f in files:
        tag, src = os.path.basename(f)[len("paired_"):-4], rel(f, R)
        df = pd.read_csv(f)
        for _, r in df[df.scope.isin(["event", "all", "sample_18", "sample_19", "sample_20"])].iterrows():
            comp = r.comparison.replace("/", "_vs_").replace(":", ".")
            base = f"hw_paired.{tag}.{comp}.{r.scope}"
            what = f"{tag}, {r.comparison}, {r.scope}: paired ratio of LERs (same test shots)"
            add(base + ".ratio", r.ratio, what, src, "mean over samples of the per-sample ratio" if r.scope in ("event", "all") else "one sample")
            add(base + ".ci_lo", r.ci_lo, what + ", 95% paired bootstrap lower bound", src, "Poisson bootstrap, shared weights")
            add(base + ".ci_hi", r.ci_hi, what + ", 95% paired bootstrap upper bound", src, "Poisson bootstrap, shared weights")
            add(base + ".p_boot", r.p_boot, what + ", two-sided bootstrap p for ratio = 1", src, "2 x min tail fraction")
            if r.scope.startswith("sample") and pd.notna(r.get("mcnemar_p", np.nan)):
                add(base + ".mcnemar_p", r.mcnemar_p, what + ", exact McNemar p (bases pooled)", src, "discordant shots")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    R = args.results
    for fn in (sim_seeds, sim_recovery, sim_probe, probe_curve, d5_diag, sim_d5, hardware, hw_alarm, hw_gnn, hw_paired, hw_noise_scale):
        try:
            fn(R)
        except Exception as e:  # keep going; report which section failed
            MISSING.append(f"{fn.__name__}: {type(e).__name__}: {e}")
    out = args.out or os.path.join(R, "paper", "numbers.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t = pd.DataFrame(ROWS)
    t.to_csv(out, index=False)
    print(f"{len(t)} numbers -> {out}")
    if MISSING:
        print("not computed (missing input or error):")
        for m in MISSING:
            print("  -", m)


if __name__ == "__main__":
    main()
