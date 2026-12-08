"""
tests/test_adaptive_mwpm.py

Adaptive MWPM (calibration ladder): edge probabilities re-estimated
from detection events only, shrunk toward the training model.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip("pymatching")

from src.circuits.noise_model import NoiseSpec, build_both_bases, d2_hotspot, d1_readout, d6_correlated
from src.decoders.mwpm_decoder import MWPMDecoder
from src.decoders.adaptive_mwpm import AdaptiveMWPMDecoder, estimate_edge_probs

P = 0.001


def _shots(spec, n, seed):
    cz, cx = build_both_bases(3, spec)
    dz, oz = cz.compile_detector_sampler(seed=seed).sample(n, separate_observables=True)
    dx, ox = cx.compile_detector_sampler(seed=seed + 1).sample(n, separate_observables=True)
    return cz, cx, (dz, oz, dx, ox)


def test_uncalibrated_equals_frozen():
    _, _, test = _shots(NoiseSpec(p=P), 50_000, 1)
    a = AdaptiveMWPMDecoder(3, P).evaluate(*test)
    f = MWPMDecoder(3, P).evaluate(*test)
    assert a["n_errors_z"] == f["n_errors_z"] and a["n_errors_x"] == f["n_errors_x"]


def test_estimator_tracks_training_probabilities():
    """
    The pairwise estimator ignores errors that flip >2 detectors (decomposed Y
    errors), so it is biased: ~+9% on detector-pair edges, ~-34% on boundary
    edges for the uniform model. Decoding is unaffected (see the recovery tests),
    but the bias matters if estimates are fed to the GNN. This test pins it.
    """
    dec = AdaptiveMWPMDecoder(3, P)
    cz, _, _ = _shots(NoiseSpec(p=P), 1, 0)
    dets = cz.compile_detector_sampler(seed=5).sample(1_000_000)
    s = dec._structure["z"]
    est = estimate_edge_probs(dets, s)
    true = np.array([e[3] for e in s])
    boundary = np.array([e[1] == -1 for e in s])
    r = est / true
    assert np.corrcoef(np.log(est), np.log(true))[0, 1] > 0.8
    assert 0.95 < np.median(r[~boundary]) < 1.25
    assert 0.5 < np.median(r[boundary]) < 0.85


def test_estimator_sees_hotspot():
    spec = d2_hotspot(P, 3, 50)
    cz, _, _ = _shots(spec, 1, 0)
    dec = AdaptiveMWPMDecoder(3, P, n0=0)
    p = dec.calibrated_probs(cz.compile_detector_sampler(seed=6).sample(200_000), "z")
    prior = np.array([e[3] for e in dec._structure["z"]])
    assert (p / prior).max() > 10                     # some edges near the hot qubit jump


@pytest.mark.parametrize("spec", [d2_hotspot(P, 3, 50), d1_readout(P, 3, 20)], ids=["hotspot", "readout"])
def test_recalibration_recovers_oracle(spec):
    cz, cx, test = _shots(spec, 200_000, 11)
    oracle = MWPMDecoder.from_circuits(3, cz, cx).evaluate(*test)["ler_combined"]
    frozen = MWPMDecoder(3, P).evaluate(*test)["ler_combined"]
    calz = cz.compile_detector_sampler(seed=21).sample(100_000)
    calx = cx.compile_detector_sampler(seed=22).sample(100_000)
    adapt = AdaptiveMWPMDecoder(3, P, n0=1e3).calibrate(calz, calx).evaluate(*test)["ler_combined"]
    assert frozen > 1.15 * oracle                      # drift hurts the frozen decoder
    assert adapt < 1.06 * oracle                       # recalibration recovers it


def test_prior_prevents_collapse_with_few_shots():
    cz, cx, test = _shots(NoiseSpec(p=P), 200_000, 31)
    frozen = MWPMDecoder(3, P).evaluate(*test)["ler_combined"]
    calz = cz.compile_detector_sampler(seed=41).sample(1000)
    calx = cx.compile_detector_sampler(seed=42).sample(1000)
    with_prior = AdaptiveMWPMDecoder(3, P, n0=1e3).calibrate(calz, calx).evaluate(*test)["ler_combined"]
    raw = AdaptiveMWPMDecoder(3, P, n0=0).calibrate(calz, calx).evaluate(*test)["ler_combined"]
    assert with_prior < 1.15 * frozen
    assert raw > 2 * frozen                            # documents why the prior is needed


def test_reweighting_cannot_fix_new_correlated_errors():
    """D6 needs a structure change, not new weights (documented limitation)."""
    spec = d6_correlated(P, 3, 0.005)
    cz, cx, test = _shots(spec, 200_000, 51)
    oracle = MWPMDecoder.from_circuits(3, cz, cx).evaluate(*test)["ler_combined"]
    calz = cz.compile_detector_sampler(seed=61).sample(100_000)
    calx = cx.compile_detector_sampler(seed=62).sample(100_000)
    adapt = AdaptiveMWPMDecoder(3, P).calibrate(calz, calx).evaluate(*test)["ler_combined"]
    assert adapt > 2 * oracle


def test_correlated_matching_option():
    """Correlated MWPM: worse than plain at d=3, better at d=5 (pymatching >= 2.3)."""
    import pymatching
    if tuple(int(v) for v in pymatching.__version__.split(".")[:2]) < (2, 3):
        pytest.skip("pymatching < 2.3 has no correlated matching")
    for d, better in ((3, False), (5, True)):
        cz, cx = build_both_bases(d, NoiseSpec(p=0.003))
        n = 100_000
        dz, oz = cz.compile_detector_sampler(seed=71).sample(n, separate_observables=True)
        dx, ox = cx.compile_detector_sampler(seed=72).sample(n, separate_observables=True)
        plain = MWPMDecoder(d, 0.003).evaluate(dz, oz, dx, ox)["ler_combined"]
        corr = MWPMDecoder(d, 0.003, correlated=True).evaluate(dz, oz, dx, ox)["ler_combined"]
        assert (corr < 0.9 * plain) if better else (corr > plain)
