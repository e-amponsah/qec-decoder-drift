"""
tests/test_gnn_calibration.py

Giving a trained GNN new calibration information by rebuilding its input
graph (DualChannelGNNDecoder.set_noise_model / set_edge_probs).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
pytest.importorskip("pymatching")

from src.circuits.noise_model import NoiseSpec, build_both_bases, d2_hotspot, d6_correlated
from src.circuits.surface_code import get_detector_error_model
from src.decoders.adaptive_mwpm import AdaptiveMWPMDecoder
from src.decoders.gnn_decoder import DualChannelGNNDecoder

P = 0.001


@pytest.fixture(scope="module")
def gnn():
    g = DualChannelGNNDecoder(3, P, hidden_dim=16, num_layers=2, heads=2)
    g.gnn_z.eval(); g.gnn_x.eval()
    return g


def _syn(spec, n=64):
    cz, cx = build_both_bases(3, spec)
    return cz, cx, cz.compile_detector_sampler(seed=1).sample(n), cx.compile_detector_sampler(seed=2).sample(n)


def test_rebuild_from_training_model_is_identity(gnn):
    tz, tx, sz, sx = _syn(NoiseSpec(p=P))
    before = gnn.predict_logits_batch(sz, sx)
    gnn.set_noise_model(get_detector_error_model(tz), get_detector_error_model(tx))
    after = gnn.predict_logits_batch(sz, sx)
    assert np.abs(before[0] - after[0]).max() < 1e-3 and np.abs(before[1] - after[1]).max() < 1e-3


def test_set_edge_probs_updates_every_edge(gnn):
    tz, tx, _, _ = _syn(NoiseSpec(p=P), 1)
    gnn.set_noise_model(get_detector_error_model(tz), get_detector_error_model(tx))
    cz, cx, _, _ = _syn(d2_hotspot(P, 3, 50), 1)
    ad = AdaptiveMWPMDecoder(3, P, n0=0).calibrate(cz.compile_detector_sampler(seed=3).sample(50_000),
                                                    cx.compile_detector_sampler(seed=4).sample(50_000))
    old = gnn.decoder_graph_z["edge_prob"].copy()
    gnn.set_edge_probs(ad.edge_prob_dict("z"), ad.edge_prob_dict("x"))
    new = gnn.decoder_graph_z["edge_prob"]
    assert len(new) == len(old) and (new != old).mean() > 0.9 and (new / old).max() > 10
    assert np.allclose(gnn._graph_tensors_z["edge_attr"][: len(new), 0].numpy(), new)


def test_oracle_graph_can_change_structure(gnn):
    """D6 adds edges; the GNN accepts the new graph (message passing is size-agnostic)."""
    cz, cx, sz, sx = _syn(d6_correlated(P, 3, 0.005))
    tz, tx, _, _ = _syn(NoiseSpec(p=P), 1)
    gnn.set_noise_model(get_detector_error_model(cz), get_detector_error_model(cx))
    lz, lx = gnn.predict_logits_batch(sz, sx)
    assert lz.shape == (64,) and np.isfinite(lz).all()
    gnn.set_noise_model(get_detector_error_model(tz), get_detector_error_model(tx))
