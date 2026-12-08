"""
tests/test_noise_model.py

Drift generator (src/circuits/noise_model.py):
  * uniform NoiseSpec reproduces the project's existing circuits exactly
  * each drift type changes what it should and nothing else
  * the divergence metric is 0 for no drift and grows with drift size
"""
import os
import sys

import numpy as np
import pytest
import stim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.circuits.noise_model import (
    NoiseSpec, build_noisy_circuit, dem_errors, kl_divergence, drift_divergence, qubit_roles, noiseless_circuit,
    d0_global, d1_readout, d2_hotspot, d3_bias, d4_gradient, d5_intra_run, d6_correlated, _biased_2q,
)
from src.circuits.surface_code import build_both_basis_circuits, get_detector_error_model

P = 0.001


def _max_dem_diff(a, b):
    ea, eb = dem_errors(a), dem_errors(b)
    return max(abs(ea.get(k, 0.0) - eb.get(k, 0.0)) for k in set(ea) | set(eb))


@pytest.mark.parametrize("distance", [3, 5])
def test_uniform_reproduces_project_circuits(distance):
    cz, cx = build_both_basis_circuits(distance, P)
    for basis, ref in (("z", cz), ("x", cx)):
        ours = build_noisy_circuit(distance, NoiseSpec(p=P), basis)
        assert ours.num_detectors == ref.num_detectors
        assert ours.num_observables == ref.num_observables
        assert _max_dem_diff(ours, ref) < 1e-15


def test_custom_rounds():
    cz, _ = build_both_basis_circuits(3, P, rounds=5)
    assert _max_dem_diff(build_noisy_circuit(3, NoiseSpec(p=P), "z", rounds=5), cz) < 1e-15


def test_d0_equals_scaled_uniform():
    cz, _ = build_both_basis_circuits(3, 4 * P)
    assert _max_dem_diff(build_noisy_circuit(3, d0_global(P, 4), "z"), cz) < 1e-15


def test_kl_zero_without_drift_and_positive_with_drift():
    assert drift_divergence(3, P, NoiseSpec(p=P)) == pytest.approx(0.0, abs=1e-12)
    assert drift_divergence(3, P, d0_global(P, 2)) > 0


@pytest.mark.parametrize("make", [
    lambda v: d0_global(P, v),
    lambda v: d1_readout(P, 3, v),
    lambda v: d2_hotspot(P, 3, v),
    lambda v: d5_intra_run(P, 3, v),
])
def test_divergence_monotonic_in_scale(make):
    kls = [drift_divergence(3, P, make(v)) for v in (1.0, 2.0, 5.0)]
    assert kls[0] == pytest.approx(0.0, abs=1e-12) and kls[0] < kls[1] < kls[2]


def test_divergence_monotonic_bias_gradient_correlated():
    assert drift_divergence(3, P, d3_bias(P, 0.5)) == pytest.approx(0.0, abs=1e-12)
    assert drift_divergence(3, P, d3_bias(P, 3)) < drift_divergence(3, P, d3_bias(P, 30))
    assert drift_divergence(3, P, d4_gradient(P, 3, 0.3)) < drift_divergence(3, P, d4_gradient(P, 3, 0.8))
    assert drift_divergence(3, P, d6_correlated(P, 3, 0.0005)) < drift_divergence(3, P, d6_correlated(P, 3, 0.002))


def test_hotspot_only_touches_chosen_qubit():
    spec = d2_hotspot(P, 3, 20.0, k=1)
    (hot,) = list(spec.space["gate1"])
    data, meas, _ = qubit_roles(noiseless_circuit(3))
    for q in data + meas:
        expect = 20.0 if q == hot else 1.0
        assert spec.rate("meas", q, 0) == pytest.approx(P * expect)


def test_d1_scales_only_measurement():
    spec = d1_readout(P, 3, 4.0)
    q = qubit_roles(noiseless_circuit(3))[0][0]
    assert spec.rate("meas", q, 0) == pytest.approx(4 * P)
    assert spec.rate("gate2", q, 0) == pytest.approx(P)


def test_bias_keeps_total_probability_and_is_uniform_at_half():
    probs = _biased_2q(0.01, 0.5)
    assert sum(probs) == pytest.approx(0.01) and max(probs) == pytest.approx(min(probs))
    probs = _biased_2q(0.01, 10.0)
    assert sum(probs) == pytest.approx(0.01) and max(probs) > 10 * min(probs)
    # eta = 0.5 builds the same circuit as no bias
    assert _max_dem_diff(build_noisy_circuit(3, d3_bias(P, 0.5), "z"), build_noisy_circuit(3, NoiseSpec(p=P), "z")) < 1e-15


def test_gradient_has_mean_factor_one():
    spec = d4_gradient(P, 3, 0.6)
    f = np.array(list(spec.space["gate2"].values()))
    assert f.min() == pytest.approx(0.4) and f.max() == pytest.approx(1.6) and f.mean() == pytest.approx(1.0, abs=0.05)
    with pytest.raises(ValueError):
        d4_gradient(P, 3, 1.2)


def test_intra_run_endpoints():
    lin = d5_intra_run(P, 3, 4.0)
    assert lin.time(0) == pytest.approx(1.0) and lin.time(8) == pytest.approx(4.0)
    step = d5_intra_run(P, 3, 3.0, mode="step")
    assert step.time(0) == 1.0 and step.time(8) == 3.0


def test_correlated_pairs_are_neighbouring_data_qubits():
    spec = d6_correlated(P, 3, 0.001, n_pairs=3, seed=1)
    data, _, coords = qubit_roles(noiseless_circuit(3))
    assert len(spec.correlated) == 3
    for a, b, pc in spec.correlated:
        assert a in data and b in data and pc == 0.001
        assert abs(coords[a][0] - coords[b][0]) + abs(coords[a][1] - coords[b][1]) == pytest.approx(2.0)


@pytest.mark.parametrize("spec", [
    d0_global(P, 3), d1_readout(P, 3, 3), d2_hotspot(P, 3, 10, k=2), d3_bias(P, 10),
    d4_gradient(P, 3, 0.5), d5_intra_run(P, 3, 3, mode="step"), d6_correlated(P, 3, 0.001),
])
def test_every_drift_builds_decodable_circuits(spec):
    for basis in ("z", "x"):
        c = build_noisy_circuit(3, spec, basis)
        get_detector_error_model(c)                      # decomposable for MWPM / decoder graph
        det, obs = c.compile_detector_sampler().sample(64, separate_observables=True)
        assert det.shape == (64, 72) and obs.shape == (64, 1)


# ─── Additions: second drift measure, registry, drifted data ──────

from src.circuits.noise_model import (
    DRIFT_TYPES, make_drift_spec, drift_levels, drift_extra, drift_metrics, matching_weight_shift, build_both_bases,
)


def test_weight_shift_zero_without_drift_and_monotonic():
    c = build_noisy_circuit(3, NoiseSpec(p=P), "z")
    assert matching_weight_shift(c, c) == pytest.approx(0.0, abs=1e-12)
    s = [drift_metrics(3, P, d2_hotspot(P, 3, v))["weight_shift"] for v in (2, 10, 50)]
    assert s[0] < s[1] < s[2]


def test_weight_shift_is_size_independent_for_global_drift():
    a = drift_metrics(3, P, d0_global(P, 3))["weight_shift"]
    b = drift_metrics(5, P, d0_global(P, 3))["weight_shift"]
    assert a == pytest.approx(b, rel=0.1)


@pytest.mark.parametrize("name", sorted(DRIFT_TYPES))
def test_registry_identity_level_is_no_drift(name):
    identity = DRIFT_TYPES[name][3]
    assert identity in DRIFT_TYPES[name][2]
    m = drift_metrics(3, P, make_drift_spec(name, P, 3, identity))
    assert m["kl"] == pytest.approx(0.0, abs=1e-12) and m["weight_shift"] == pytest.approx(0.0, abs=1e-12)


def test_registry_config_override_and_errors():
    cfg = {"structured_drift": {"d2_hotspot": {"levels": [1, 4], "k": 2}}}
    assert drift_levels("d2_hotspot", cfg) == [1, 4] and drift_extra("d2_hotspot", cfg) == {"k": 2}
    assert drift_levels("d1_readout", cfg) == DRIFT_TYPES["d1_readout"][2]
    assert len(make_drift_spec("d2_hotspot", P, 3, 4, k=2).space["gate1"]) == 2
    with pytest.raises(KeyError):
        make_drift_spec("d9_nope", P, 3, 1.0)


def test_generate_dataset_from_spec_shapes():
    pytest.importorskip("torch")
    from src.training.dataset import generate_dataset_from_spec
    ds = generate_dataset_from_spec(3, d2_hotspot(P, 3, 10), num_shots=200, seed=1)
    assert ds["syndromes_z"].shape == (200, 72) and ds["observables_x"].shape == (200, 1)


@pytest.mark.parametrize("p_corr,max_ratio", [(0.0002, 1.03), (0.005, 0.5)])
def test_oracle_mwpm_never_worse_than_frozen_under_correlated_drift(p_corr, max_ratio):
    """Regression: with naive edge merging the D6 oracle was ~20-40% WORSE than frozen MWPM."""
    pytest.importorskip("pymatching")
    from src.decoders.mwpm_decoder import MWPMDecoder
    cz, cx = build_both_bases(3, d6_correlated(P, 3, p_corr))
    n = 200_000
    dz, oz = cz.compile_detector_sampler(seed=3).sample(n, separate_observables=True)
    dx, ox = cx.compile_detector_sampler(seed=4).sample(n, separate_observables=True)
    frozen = MWPMDecoder(3, P).evaluate(dz, oz, dx, ox)
    oracle = MWPMDecoder.from_circuits(3, cz, cx).evaluate(dz, oz, dx, ox)
    assert oracle["ler_combined"] <= frozen["ler_combined"] * max_ratio


def test_conflict_aware_matching_equals_pymatching_without_conflicts():
    pymatching = pytest.importorskip("pymatching")
    from src.decoders.mwpm_decoder import matching_from_dem
    from src.circuits.surface_code import get_detector_error_model as gdem
    for spec in (NoiseSpec(p=P), d2_hotspot(P, 3, 20)):
        c = build_noisy_circuit(3, spec, "z")
        det, _ = c.compile_detector_sampler(seed=5).sample(20_000, separate_observables=True)
        a = pymatching.Matching.from_detector_error_model(gdem(c)).decode_batch(det)
        b = matching_from_dem(gdem(c)).decode_batch(det)
        assert (a == b).all()
