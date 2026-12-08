"""
tests/test_si1000.py

SI1000 noise model (Gidney & Fowler 2021) on the standard rotated surface-code
circuit, and the project-wide noise-model switch (cfg["noise"]["model"]).
"""
import os
import sys

import numpy as np
import pytest
import stim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.circuits.noise_model import (
    NoiseSpec, build_noisy_circuit, build_both_bases, set_default_noise_model, get_default_noise_model,
    qubit_roles, noiseless_circuit, d2_hotspot, d6_correlated, drift_metrics, DRIFT_TYPES, make_drift_spec,
)
from src.circuits.surface_code import build_both_basis_circuits, get_detector_error_model

P = 0.001


def _channels(c: stim.Circuit):
    """{(gate, prob): total targets} over the flattened circuit."""
    out = {}
    for ins in c.flattened():
        if ins.name in ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Z_ERROR"):
            k = (ins.name, round(ins.gate_args_copy()[0], 12))
            out[k] = out.get(k, 0) + len(ins.targets_copy())
    return out


def test_si1000_rates():
    ch = _channels(build_noisy_circuit(3, NoiseSpec(p=P, model="si1000"), "z"))
    probs = {k[1] for k in ch}
    assert ("DEPOLARIZE2", P) in ch                 # 2-qubit gates: p
    assert ("DEPOLARIZE1", P / 10) in ch            # 1-qubit gates and idle: p/10
    assert ("DEPOLARIZE1", 2 * P) in ch             # resonator idle during measurement: 2p
    assert ("X_ERROR", 5 * P) in ch                 # measurement flip: 5p
    assert ("X_ERROR", 2 * P) in ch                 # reset flip: 2p
    assert probs <= {P, P / 10, 2 * P, 5 * P}


def test_si1000_every_qubit_noisy_every_layer():
    """Each layer (TICK to TICK) with an operation puts some noise on every qubit."""
    c = build_noisy_circuit(3, NoiseSpec(p=P, model="si1000"), "z")
    data, meas, _ = qubit_roles(noiseless_circuit(3))
    allq = set(data) | set(meas)
    layer, ops = set(), False
    for ins in c:
        if ins.name == "TICK":
            if ops:
                assert layer == allq
            layer, ops = set(), False
        elif ins.name in ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Z_ERROR"):
            layer.update(t.value for t in ins.targets_copy())
        elif ins.name not in ("DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"):
            ops = True


def test_si1000_detectors_and_decomposition():
    for d in (3, 5):
        cz, cx = build_both_bases(d, NoiseSpec(p=P, model="si1000"))
        ref = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=3 * d)
        assert cz.num_detectors == ref.num_detectors and cz.num_observables == 1
        get_detector_error_model(cz); get_detector_error_model(cx)


def test_project_switch_routes_surface_code_circuits():
    set_default_noise_model("si1000")
    assert NoiseSpec(p=P).model == "si1000"
    cz, _ = build_both_basis_circuits(3, P)
    ours = build_noisy_circuit(3, NoiseSpec(p=P, model="si1000"), "z")
    assert str(cz) == str(ours)
    with pytest.raises(ValueError):
        build_both_basis_circuits(3, P, p_measure=2 * P)
    set_default_noise_model("uniform")
    cz_u, _ = build_both_basis_circuits(3, P)
    assert str(cz_u) != str(cz)


def test_load_config_sets_model(tmp_path):
    from src.utils.config import load_config
    cfg = load_config("configs/base_config.yaml")
    assert cfg["noise"]["model"] == "si1000" and get_default_noise_model() == "si1000"


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        set_default_noise_model("si2000")


@pytest.mark.parametrize("name", sorted(DRIFT_TYPES))
def test_drift_types_under_si1000(name):
    set_default_noise_model("si1000")
    _, _, levels, identity = DRIFT_TYPES[name]
    m0 = drift_metrics(3, P, make_drift_spec(name, P, 3, identity))
    m1 = drift_metrics(3, P, make_drift_spec(name, P, 3, levels[-1]))
    assert m0["kl"] == pytest.approx(0, abs=1e-12) and m1["kl"] > 0 and m1["weight_shift"] > 0


def test_si1000_hotspot_includes_resonator_idle():
    set_default_noise_model("si1000")
    spec = d2_hotspot(P, 3, 10)
    (hot,) = list(spec.space["gate1"])
    assert spec.rate("res_idle", hot, 0) == pytest.approx(10 * 2 * P)


def test_si1000_mwpm_below_threshold():
    pytest.importorskip("pymatching")
    from src.decoders.mwpm_decoder import MWPMDecoder
    set_default_noise_model("si1000")
    lers = []
    for d in (3, 5):
        cz, cx = build_both_bases(d, NoiseSpec(p=P))
        n = 100_000
        dz, oz = cz.compile_detector_sampler(seed=1).sample(n, separate_observables=True)
        dx, ox = cx.compile_detector_sampler(seed=2).sample(n, separate_observables=True)
        lers.append(MWPMDecoder(d, P).evaluate(dz, oz, dx, ox)["ler_combined"])
    assert 0.007 < lers[0] < 0.02 and lers[1] < lers[0] / 2      # d3 ~1.2%, d5 ~0.26%
