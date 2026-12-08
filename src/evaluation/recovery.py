"""
src/evaluation/recovery.py

Recovery cost of recalibration, from the recovery-curve CSVs written by
scripts/run_recovery_curve.py (one row per drift, level, N, n0, repeat).

Ceiling. The "oracle" MWPM (true weights, decomposed error model) is not the
best a matching decoder can do: adaptive MWPM with many calibration shots
beats it by 4-10% even with no drift, because the measured edge weights absorb
correlations that the decomposition only approximates. The reference for
"fully recovered" is therefore

    ceiling = min(oracle LER, best median adaptive LER at the largest N)

Recovery cost. With gap(N) = (frozen - adaptive(N)) / (frozen - reference),
the fraction of the drift-induced gap closed with N calibration shots,

    N_frac = the smallest N at which gap(N) reaches `frac` (default 0.9),

found by linear interpolation of gap against log10 N between measured points.
The default reference is the ORACLE: frozen == oracle without drift, so the
gap is exactly what drift took away and the cost is purely drift recovery.
(Measured against the ceiling instead, even no-drift levels would show a gap
- the decomposition bonus - that takes ~1e5+ shots to close; that bonus is
reported separately as oracle_vs_ceiling.) This is smooth across levels and
comparable across drift types, unlike a hard "within 5%" cutoff on noisy medians.

Also reported:
    needs_recalibration  frozen is worse than ceiling by more than `min_gap`
    harm                 max over N of median adaptive / frozen - 1 (the cost of
                         recalibrating with too few shots; prior-strength trade-off)
    censored             'below' if the first N already closes the gap,
                         'above' if even the largest N does not
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def add_ceiling(df: pd.DataFrame) -> pd.DataFrame:
    """Per (drift, level): ler_ceiling, ratio_vs_ceiling, frozen_vs_ceiling."""
    df = df.copy()
    nmax = df.N.max()
    med = df[df.N == nmax].groupby(["drift", "level", "n0"]).ler_adaptive.median()
    best = med.groupby(level=["drift", "level"]).min().rename("best_adaptive")
    orc = df.groupby(["drift", "level"]).ler_oracle.first()
    ceiling = pd.concat([best, orc], axis=1).min(axis=1).rename("ler_ceiling")
    df = df.merge(ceiling.reset_index(), on=["drift", "level"], how="left")
    df["ratio_vs_ceiling"] = df.ler_adaptive / df.ler_ceiling
    df["frozen_vs_ceiling"] = df.ler_frozen / df.ler_ceiling
    return df


def shots_to_close(Ns, gaps, frac: float = 0.9):
    """(N, censored) at which gaps first reach frac, log-linear interpolation."""
    Ns, gaps = np.asarray(Ns, float), np.asarray(gaps, float)
    order = np.argsort(Ns)
    Ns, gaps = Ns[order], gaps[order]
    if gaps[0] >= frac:
        return Ns[0], "below"
    for k in range(1, len(Ns)):
        if gaps[k] >= frac:
            g0, g1 = gaps[k - 1], gaps[k]
            t = (frac - g0) / (g1 - g0) if g1 != g0 else 1.0
            return 10 ** (math.log10(Ns[k - 1]) + t * (math.log10(Ns[k]) - math.log10(Ns[k - 1]))), ""
    return float("nan"), "above"


def recovery_cost(df: pd.DataFrame, frac: float = 0.9, min_gap: float = 0.05, ref: str = "oracle") -> pd.DataFrame:
    """One row per (drift, level, n0). ref: 'oracle' (drift recovery) or 'ceiling'."""
    if ref not in ("oracle", "ceiling"):
        raise ValueError("ref must be 'oracle' or 'ceiling'")
    if "ler_ceiling" not in df:
        df = add_ceiling(df)
    rows = []
    for (drift, level, n0), g in df.groupby(["drift", "level", "n0"]):
        med = g.groupby("N").ler_adaptive.median()
        frozen, ceiling = g.ler_frozen.iloc[0], g.ler_ceiling.iloc[0]
        target = g.ler_oracle.iloc[0] if ref == "oracle" else ceiling
        gap_total = frozen - target
        needs = frozen / target - 1 > min_gap
        gaps = (frozen - med.values) / gap_total if gap_total > 0 else np.ones(len(med))
        N, cens = shots_to_close(med.index.values, gaps, frac) if needs else (float("nan"), "")
        rows.append({
            "drift": drift, "level": level, "n0": n0,
            "kl": g.kl.iloc[0], "weight_shift": g.weight_shift.iloc[0],
            "ler_frozen": frozen, "ler_oracle": g.ler_oracle.iloc[0], "ler_ceiling": ceiling,
            "frozen_vs_oracle": frozen / g.ler_oracle.iloc[0],
            "frozen_vs_ceiling": frozen / ceiling, "oracle_vs_ceiling": g.ler_oracle.iloc[0] / ceiling,
            "best_vs_ceiling": float(med.min() / ceiling), "ref": ref,
            "needs_recalibration": needs,
            f"shots_to_{int(frac * 100)}pct": N, "censored": cens,
            "gap_closed_at_max_N": float(gaps[-1]),
            "harm": float(max(0.0, (med / frozen).max() - 1)),
        })
    return pd.DataFrame(rows)
