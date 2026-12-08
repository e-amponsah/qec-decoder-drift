"""Learned decoder on hardware circuits (src/hardware/learned.py)."""
import os
import sys

import numpy as np
import pytest
import stim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.hardware.learned import (scale_circuit_noise, match_noise_scale, CircuitStream, HardwareGNN,  # noqa: E402
                                  sim_batches, mixed_batches)


def _circ(p=0.002, rounds=3):
    return stim.Circuit.generated("surface_code:rotated_memory_z", rounds=rounds, distance=3,
                                  after_clifford_depolarization=p, before_measure_flip_probability=p,
                                  after_reset_flip_probability=p, before_round_data_depolarization=p)


def test_scale_circuit_noise():
    c = _circ(0.002)
    c2 = scale_circuit_noise(c, 2.0)
    assert c2.num_detectors == c.num_detectors
    noisy = lambda circ: sorted(x for i in circ.flattened() if i.name in ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "M")
                                for x in i.gate_args_copy())
    a, b = noisy(c), noisy(c2)
    assert a
    np.testing.assert_allclose(b, [2 * x for x in a])
    assert scale_circuit_noise(c, 1.0) == c
    big = scale_circuit_noise(c, 1e4)               # capped, still a valid circuit
    big.compile_detector_sampler().sample(10)


def test_match_noise_scale():
    c = _circ(0.002)
    target = scale_circuit_noise(c, 1.7).compile_detector_sampler(seed=5).sample(40_000).mean()
    assert match_noise_scale(c, target, shots=40_000) == pytest.approx(1.7, rel=0.08)


def test_streams_and_mixing():
    c = _circ()
    s = CircuitStream(c, (0.5, 2.0), pool_size=3, seed=1)
    d, o = s.sample(101)
    assert d.shape == (101, c.num_detectors) and o.shape == (101,)
    real_d, real_o = np.ones((10, c.num_detectors), bool), np.ones(10, bool)
    bd, bo = next(mixed_batches(real_d, real_o, s, 8, real_frac=0.5))
    assert bd.shape == (8, c.num_detectors) and bd[:4].all() and bo[:4].all()


@pytest.mark.skipif(not os.environ.get("QEC_SLOW_TESTS"), reason="trains a small GNN for 300 steps on CPU "
                    "(minutes on a fast machine, ~20+ min on a laptop); set QEC_SLOW_TESTS=1 to run")
def test_gnn_learns_something():
    c = _circ(0.004, rounds=2)
    net = HardwareGNN(c, hidden_dim=32, num_layers=3)
    s = CircuitStream(c, None, seed=2)
    val = CircuitStream(c, None, seed=3).sample(2000)
    base = float(np.mean(val[1]))                  # LER of always predicting "no flip"
    res = net.train(sim_batches(s, 128), 300, 3e-3, val=val, eval_every=100, log=lambda *a: None)
    assert res["best_val"] < base                  # beats the constant predictor
    st = net.state(); m = net.clone(); m.load_state(st)
    np.testing.assert_array_equal(m.predict(val[0][:50]), net.predict(val[0][:50]))
