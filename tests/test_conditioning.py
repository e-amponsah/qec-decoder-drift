"""
tests/test_conditioning.py

Noise-conditioned GNN: log-weight edge feature, per-shot edge features in a
batch, edge probabilities of any noise model on the trained graph, and the
pool conditioner used in training.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
pytest.importorskip("pymatching")

from src.circuits.noise_model import NoiseSpec, build_both_bases, d2_hotspot, d6_correlated, set_default_noise_model
from src.circuits.surface_code import get_detector_error_model
from src.decoders.gnn_decoder import DualChannelGNNDecoder, edge_feature, make_graph_batch
from src.training.streaming import StimStream, RangeNoise
from src.training.conditioning import PoolConditioner

P = 0.001


def _gnn(prob_feature="logw"):
    g = DualChannelGNNDecoder(3, P, hidden_dim=16, num_layers=2, heads=2, prob_feature=prob_feature)
    g.gnn_z.eval(); g.gnn_x.eval()
    return g


def test_edge_feature_transforms():
    p = np.array([1e-4, 1e-3, 1e-2])
    assert np.array_equal(edge_feature(p, "raw"), p)
    lw = edge_feature(p, "logw")
    assert np.allclose(lw, np.log((1 - p) / p) / 10, atol=1e-6) and lw[0] > lw[1] > lw[2]
    assert np.allclose(edge_feature(torch.tensor(p), "logw").numpy(), lw, atol=1e-6)
    with pytest.raises(ValueError):
        edge_feature(p, "bogus")


def test_raw_feature_unchanged_for_existing_checkpoints():
    g = _gnn("raw")
    gt = g._graph_tensors_z
    E = gt["num_edges"]
    assert np.allclose(gt["edge_attr"][:E, 0].numpy(), g.decoder_graph_z["edge_prob"])


def test_per_shot_edge_features():
    g = _gnn()
    gt = g._graph_tensors_z
    E, B = gt["num_edges"], 4
    syn = np.zeros((B, 72), dtype=bool); syn[:, 5] = True
    own = gt["edge_attr"][:E, 0].unsqueeze(0).repeat(B, 1)
    a = make_graph_batch(gt, syn)
    b = make_graph_batch(gt, syn, edge_feat=own)
    assert torch.equal(a.edge_attr, b.edge_attr)
    feats = own.clone(); feats[2] += 0.5                     # change shot 2 only
    c = make_graph_batch(gt, syn, edge_feat=feats)
    per_shot = c.edge_attr[:, 0].reshape(B, 2 * E)
    assert torch.allclose(per_shot[2], torch.cat([feats[2], feats[2]]))
    assert torch.equal(per_shot[0], a.edge_attr[:, 0].reshape(B, 2 * E)[0])
    assert torch.equal(c.edge_attr[:, 1:], a.edge_attr[:, 1:])  # edge types untouched
    with torch.no_grad():
        la, lc = g.gnn_z(a).squeeze(-1), g.gnn_z(c).squeeze(-1)
    assert torch.allclose(la[[0, 1, 3]], lc[[0, 1, 3]], atol=1e-6) and not torch.isclose(la[2], lc[2])
    with pytest.raises(ValueError):
        make_graph_batch(gt, syn, edge_feat=feats[:, :-1])


@pytest.mark.parametrize("model", ["uniform", "si1000"])
def test_graph_edge_probs_of_training_model_are_the_graph(model):
    set_default_noise_model(model)
    g = _gnn()
    tz, tx = build_both_bases(3, NoiseSpec(p=P))
    for b, c in (("z", tz), ("x", tx)):
        own = getattr(g, f"decoder_graph_{b}")["edge_prob"]
        assert np.allclose(g.graph_edge_probs(get_detector_error_model(c), b), own, rtol=1e-3)  # decomposition order


def test_keep_structure_updates_probs_only():
    g = _gnn()
    E = g._graph_tensors_z["num_edges"]
    old = g.decoder_graph_z["edge_prob"].copy()
    cz, cx = build_both_bases(3, d2_hotspot(P, 3, 50))
    g.set_noise_model(get_detector_error_model(cz), get_detector_error_model(cx), keep_structure=True)
    assert g._graph_tensors_z["num_edges"] == E and (g.decoder_graph_z["edge_prob"] / old).max() > 10
    cz, cx = build_both_bases(3, d6_correlated(P, 3, 0.005))
    g.set_noise_model(get_detector_error_model(cz), get_detector_error_model(cx), keep_structure=True)
    assert g._graph_tensors_z["num_edges"] == E                 # new D6 edges dropped


def test_pool_conditioner_rows_and_sources():
    g = _gnn()
    stream = StimStream(3, RangeNoise(P, drift_types=("d2_hotspot",), drift_prob=1.0), shots_per_epoch=256,
                        pool_size=8, mix=4, seed=1, with_spec=True)
    cond = PoolConditioner(g, stream, source="mixed", calib_shots=(2000,), seed=2)
    batch = next(iter(stream.batches(64)))
    E = g._graph_tensors_z["num_edges"]
    assert cond.feats["z"].shape == (8, E) and cond.feats["x"].shape == (8, E)
    assert {k.split(":")[0] for k in cond.kinds} == {"true", "estimated"}
    f = cond.batch_features("z", batch[4])
    assert f.shape == (64, E) and torch.equal(f[0], cond.feats["z"][batch[4][0]])
    # estimated rows track the truth for the same noise model
    i = cond.kinds.index("estimated:2000")
    pt, _, _ = cond.member_probs(stream.pool[i], True, 0)
    lw_true = edge_feature(pt, "logw")
    assert np.corrcoef(lw_true, cond.feats["z"][i].numpy())[0, 1] > 0.6
    with pytest.raises(ValueError):
        PoolConditioner(g, StimStream(3, RangeNoise(P), shots_per_epoch=64), source="true")


def test_one_epoch_conditioned_training(tmp_path):
    from src.training.dataset import SyndromeDataset, generate_dataset
    from src.training.train_gnn import train_gnn
    g = _gnn()
    val = SyndromeDataset(generate_dataset(3, P, num_shots=256, seed=9))
    stream = StimStream(3, RangeNoise(P, drift_types=("d1_readout", "d2_hotspot"), drift_prob=0.7),
                        shots_per_epoch=256, pool_size=4, mix=2, seed=3, with_spec=True)
    cond = PoolConditioner(g, stream, source="mixed", calib_shots=(1000,), seed=4)
    hist = train_gnn(g, stream, val, max_epochs=1, batch_size=64, save_dir=str(tmp_path), run_name="c",
                     use_amp=False, protocol={"warmup_steps": 1}, conditioner=cond)
    assert np.isfinite(hist["train_loss_z"][0]) and os.path.exists(tmp_path / "c_best_z.pt")
