"""Google hardware-data loader (src/hardware/google_qec.py) on synthetic data in the released layout."""
import json
import os
import sys

import numpy as np
import pytest
import stim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.hardware import google_qec as g  # noqa: E402


def _write_leaf(root, group, patch, basis, rounds, p, shots, seed):
    d = os.path.join(root, group, patch, basis, f"r{rounds:02d}")
    os.makedirs(os.path.join(d, "decoding_results", "fake_pathway"), exist_ok=True)
    kw = dict(rounds=rounds, distance=3)
    ideal = stim.Circuit.generated("surface_code:rotated_memory_z", **kw)
    noisy = stim.Circuit.generated("surface_code:rotated_memory_z", after_clifford_depolarization=p,
                                   before_measure_flip_probability=p, after_reset_flip_probability=p, **kw)
    ideal.to_file(os.path.join(d, "circuit_ideal.stim"))
    noisy.to_file(os.path.join(d, "circuit_noisy_si1000.stim"))   # stands in for the SI1000 circuit
    dets, obs = noisy.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    stim.write_shot_data_file(data=dets, path=os.path.join(d, "detection_events.b8"), format="b8",
                              num_detectors=noisy.num_detectors)
    stim.write_shot_data_file(data=obs, path=os.path.join(d, "obs_flips_actual.b8"), format="b8",
                              num_observables=1)
    dem = noisy.detector_error_model(decompose_errors=True)
    dem.to_file(os.path.join(d, "decoding_results", "fake_pathway", "error_model.dem"))
    stim.write_shot_data_file(data=obs, path=os.path.join(d, "decoding_results", "fake_pathway",
                                                          "obs_flips_predicted.b8"), format="b8", num_observables=1)
    with open(os.path.join(d, "metadata.json"), "w") as f:
        json.dump({"basis": basis, "rounds": rounds, "shots": shots, "distance": 3}, f)
    return d, dets, obs[:, 0]


def test_discover_load_and_decode(tmp_path):
    root = str(tmp_path)
    d, dets, obs = _write_leaf(root, "sample_00", "d3_at_q5_5", "Z", 5, 0.004, 4000, 1)
    _write_leaf(root, "sample_01", "d3_at_q5_5", "Z", 5, 0.004, 4000, 2)
    leaves = g.discover(root)
    assert [(l.group, l.patch, l.basis, l.rounds, l.distance, l.shots) for l in leaves] == [
        ("sample_00", "d3_at_q5_5", "Z", 5, 3, 4000), ("sample_01", "d3_at_q5_5", "Z", 5, 3, 4000)]
    assert g.discover(root, groups=["sample_01"])[0].group == "sample_01"
    assert g.discover(root, rounds=[7]) == []

    ld, lo = g.load_shots(d)
    np.testing.assert_array_equal(ld, dets)
    np.testing.assert_array_equal(lo, obs)
    assert g.pathways(d) == ["fake_pathway"]
    np.testing.assert_array_equal(g.google_predictions(d, "fake_pathway"), obs)

    dem = g.prior_dem(d, "si1000")
    ler_prior = np.mean(g.decode(g.mwpm(dem), ld) != lo)
    ler_corr = np.mean(g.decode(g.correlated_mwpm(dem), ld, correlated=True) != lo)
    ad = g.Adaptive(dem, n0=1e3).calibrate(ld[:2000])
    ler_ad = np.mean(g.decode(ad.matcher(), ld) != lo)
    # Correlated matching is not guaranteed to beat plain matching on this uniform-noise d=3 toy
    # (seen before in the simulations) and 4000 shots give ~40 errors, so only check it is sane.
    assert 0 < ler_prior < 0.05 and 0 < ler_corr < 2 * ler_prior
    assert ler_ad < 2 * ler_prior          # re-estimating a correct prior must not break decoding
    assert ad.n_calib == 2000 and len(ad.probs) == len(ad.structure)


def test_split_and_eps_fit():
    cal, test = g.split_halves(11, seed=0)
    assert len(cal) == 5 and len(test) == 6 and not set(cal) & set(test)
    rounds = np.array([10, 30, 50, 70])
    eps_true, a = 0.004, 0.97
    ler = (1 - a * (1 - 2 * eps_true) ** rounds) / 2
    eps, a_fit = g.fit_error_per_cycle(rounds, ler)
    assert eps == pytest.approx(eps_true, rel=1e-6) and a_fit == pytest.approx(a, rel=1e-6)


def test_reweighted_dem_and_weight_shift():
    c = stim.Circuit.generated("surface_code:rotated_memory_z", rounds=3, distance=3,
                               after_clifford_depolarization=0.003, before_measure_flip_probability=0.003)
    dem = c.detector_error_model(decompose_errors=True)
    ad = g.Adaptive(dem, n0=1e3)
    same = g.reweighted_dem(dem, ad.structure, ad.dem_prior, ad.probs)
    p0 = [i.args_copy()[0] for i in dem.flattened() if i.type == "error"]
    p1 = [i.args_copy()[0] for i in same.flattened() if i.type == "error"]
    np.testing.assert_allclose(p1, p0, rtol=1e-9)                     # unchanged probs -> same DEM
    double = g.reweighted_dem(dem, ad.structure, ad.dem_prior, 2 * ad.probs)
    p2 = [i.args_copy()[0] for i in double.flattened() if i.type == "error"]
    np.testing.assert_allclose(p2, np.minimum(2 * np.array(p0), 0.499), rtol=1e-6)
    assert g.weight_shift(ad.probs, ad.probs) == 0
    assert g.weight_shift(2 * ad.probs, ad.probs) > 0.05
    ad.calibrate(c.compile_detector_sampler(seed=3).sample(5000))
    assert isinstance(ad.correlated_matcher(), type(g.correlated_mwpm(dem)))


def test_shots_to_close():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from run_hardware_recovery import shots_to_close
    assert shots_to_close([0, 100, 1000, 25000], [0.10, 0.09, 0.082, 0.08]) == pytest.approx(1000)
    assert np.isnan(shots_to_close([0, 100, 25000], [0.08, 0.09, 0.081]))


def test_zero_probability_errors_are_dropped():
    dem = stim.DetectorErrorModel("error(0.01) D0 D1\nerror(0) D1 D2\nerror(0.02) D2 L0\ndetector D3")
    clean = g.drop_zero_errors(dem)
    assert [i.args_copy()[0] for i in clean.flattened() if i.type == "error"] == [0.01, 0.02]
    g.mwpm(clean)                      # raised ZeroDivisionError on the raw DEM (rl_control tesseract prior)
    g.correlated_mwpm(clean)


def test_correlated_matching_with_undecomposed_hyperedges():
    dem = stim.DetectorErrorModel("error(0.01) D0 D1\nerror(0.01) D1 D2 L0\nerror(0.005) D0 D1 D2\n"
                                  "error(0.01) D0 ^ D2\nerror(0.01) D0\nerror(0.01) D2")
    clean, frac = g.drop_undecomposed_hyperedges(dem)
    assert frac == pytest.approx(0.005 / 0.055)
    assert sum(1 for i in clean.flattened() if i.type == "error") == 5
    g.correlated_mwpm(dem)             # raised ValueError before (rl_control Tesseract prior)
