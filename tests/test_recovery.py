"""
tests/test_recovery.py

Recovery-cost summary (src/evaluation/recovery.py) on synthetic curves.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.recovery import add_ceiling, recovery_cost, shots_to_close


def _curve(drift, level, frozen, oracle, adaptive_by_N, n0=1000.0, repeats=3):
    rows = []
    for N, a in adaptive_by_N.items():
        for r in range(repeats):
            rows.append({"drift": drift, "level": level, "N": N, "n0": n0, "repeat": r, "kl": level,
                         "weight_shift": level, "ler_frozen": frozen, "ler_oracle": oracle, "ler_adaptive": a})
    return rows


def test_shots_to_close_interpolates_in_log_n():
    N, c = shots_to_close([1e2, 1e3, 1e4], [0.0, 0.8, 1.0], 0.9)
    assert c == "" and N == pytest.approx(10 ** 3.5)
    assert shots_to_close([1e2, 1e3], [0.95, 1.0], 0.9) == (1e2, "below")
    N, c = shots_to_close([1e2, 1e3], [0.1, 0.5], 0.9)
    assert np.isnan(N) and c == "above"


def test_ceiling_is_min_of_oracle_and_best_adaptive():
    df = pd.DataFrame(_curve("d2", 10, 0.02, 0.01, {1e2: 0.019, 1e6: 0.0095}))
    out = add_ceiling(df)
    assert out.ler_ceiling.iloc[0] == pytest.approx(0.0095)
    df = pd.DataFrame(_curve("d2", 10, 0.02, 0.01, {1e2: 0.019, 1e6: 0.0105}))
    assert add_ceiling(df).ler_ceiling.iloc[0] == pytest.approx(0.01)


def test_recovery_cost_vs_oracle_ignores_decomposition_bonus():
    # no drift: frozen == oracle, adaptive beats both at large N (decomposition bonus)
    rows = _curve("d0", 1, 0.01, 0.01, {1e2: 0.0102, 1e4: 0.0097, 1e6: 0.0095})
    # drift: frozen 2x oracle, 90% of the gap closed between 1e3 and 1e4
    rows += _curve("d2", 50, 0.02, 0.01, {1e2: 0.019, 1e3: 0.013, 1e4: 0.0098, 1e6: 0.0096})
    cost = recovery_cost(pd.DataFrame(rows)).set_index("drift")
    assert not cost.loc["d0", "needs_recalibration"]
    assert cost.loc["d2", "needs_recalibration"]
    assert 1e3 < cost.loc["d2", "shots_to_90pct"] < 1e4
    assert cost.loc["d0", "harm"] == pytest.approx(0.02)          # 0.0102 / 0.01 - 1
    # measured against the ceiling, the no-drift level shows the bonus as a gap
    ceil = recovery_cost(pd.DataFrame(rows), ref="ceiling").set_index("drift")
    assert ceil.loc["d0", "needs_recalibration"] or ceil.loc["d0", "frozen_vs_ceiling"] > 1.04


def test_unrecoverable_drift_is_censored_above():
    rows = _curve("d6", 0.005, 0.08, 0.03, {1e2: 0.08, 1e6: 0.08})
    c = recovery_cost(pd.DataFrame(rows)).iloc[0]
    assert c.needs_recalibration and np.isnan(c.shots_to_90pct) and c.censored == "above"
