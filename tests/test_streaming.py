"""
tests/test_streaming.py

On-the-fly Stim training data (src/training/streaming.py).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch = pytest.importorskip("torch")

from src.circuits.noise_model import set_default_noise_model
from src.training.streaming import StimStream, FixedNoise, RangeNoise, make_train_loader, noise_sampler_from_cfg

P = 0.001


def test_fixed_stream_matches_dataloader_layout():
    s = StimStream(3, FixedNoise(P), shots_per_epoch=1000, seed=1)
    loader = make_train_loader(s, 128)
    assert len(loader) == 8
    batches = list(loader)
    assert len(batches) == 8
    sz, lz, sx, lx = batches[0]
    assert sz.shape == (128, 72) and lz.shape == (128, 1) and sx.shape == (128, 72) and lx.shape == (128, 1)
    assert sz.dtype == torch.float32 and set(np.unique(sz.numpy())) <= {0.0, 1.0}
    assert sum(len(b[0]) for b in batches) == 1024          # ceil(1000/128) full batches


def test_fixed_stream_label_rate_is_physical():
    s = StimStream(3, FixedNoise(P), shots_per_epoch=200_000, seed=2)
    lab = np.concatenate([b[1].numpy() for b in s.batches(1000)])
    assert 0.03 < lab.mean() < 0.045                        # ~3.7% raw logical flips at p=1e-3 (uniform)


def test_epochs_are_fresh_and_seeded():
    a = StimStream(3, FixedNoise(P), shots_per_epoch=256, seed=3)
    b = StimStream(3, FixedNoise(P), shots_per_epoch=256, seed=3)
    e1a, e1b = next(iter(a.batches(256)))[0], next(iter(b.batches(256)))[0]
    assert torch.equal(e1a, e1b)                            # same seed -> same data
    e2a = next(iter(a.batches(256)))[0]
    assert not torch.equal(e1a, e2a)                        # new epoch -> new shots


def test_range_stream_spans_range_and_mixes():
    s = StimStream(3, RangeNoise(P, 0.25, 4.0), shots_per_epoch=512, pool_size=16, mix=4, seed=4, with_spec=True)
    batch = next(iter(s.batches(128)))
    assert len(batch) == 5
    ps = np.array([spec.p for spec in s.pool])
    assert ps.min() >= 0.25 * P - 1e-12 and ps.max() <= 4 * P + 1e-12 and ps.max() / ps.min() > 2
    assert len(set(batch[4].tolist())) > 1                  # several noise models in one batch


def test_range_with_structured_drift():
    noise = RangeNoise(P, 0.5, 2.0, drift_types=("d2_hotspot", "d6_correlated", "d1_readout"), drift_prob=1.0)
    s = StimStream(3, noise, shots_per_epoch=256, pool_size=24, seed=5)
    s.refresh_pool()
    labels = {spec.label.split()[0] for spec in s.pool}
    assert labels <= {"D1", "D2", "D6"} and len(labels) >= 2
    hot = [spec for spec in s.pool if spec.label.startswith("D2")]
    if len(hot) >= 2:                                        # hotspot positions are randomised
        assert len({tuple(sorted(h.space["gate1"])) for h in hot}) > 1


def test_stream_follows_project_noise_model():
    set_default_noise_model("si1000")
    s = StimStream(3, FixedNoise(P), shots_per_epoch=50_000, seed=6)
    lab = np.concatenate([b[1].numpy() for b in s.batches(1000)])
    assert s.pool[0].model == "si1000"
    assert lab.mean() > 0.06                                # SI1000 is much noisier than uniform at equal p


def test_sampler_from_cfg():
    assert isinstance(noise_sampler_from_cfg({"noise": "fixed"}, P), FixedNoise)
    r = noise_sampler_from_cfg({"noise": "range", "range_low": 0.5, "range_high": 2, "drift_types": ["d2_hotspot"],
                                "drift_prob": 0.3}, P)
    assert isinstance(r, RangeNoise) and r.high == 2 and r.drift_prob == 0.3
    with pytest.raises(ValueError):
        noise_sampler_from_cfg({"noise": "weird"}, P)


def test_one_epoch_gnn_training_on_stream(tmp_path):
    pytest.importorskip("torch_geometric")
    from src.decoders.gnn_decoder import DualChannelGNNDecoder
    from src.training.dataset import SyndromeDataset, generate_dataset
    from src.training.train_gnn import train_gnn
    dec = DualChannelGNNDecoder(3, P, hidden_dim=16, num_layers=2, heads=2)
    val = SyndromeDataset(generate_dataset(3, P, num_shots=256, seed=9))
    stream = StimStream(3, RangeNoise(P), shots_per_epoch=256, pool_size=4, mix=2, seed=7)
    hist = train_gnn(dec, stream, val, max_epochs=1, batch_size=64, save_dir=str(tmp_path), run_name="g",
                     use_amp=False, protocol={"warmup_steps": 1})
    assert len(hist["train_loss_z"]) == 1 and np.isfinite(hist["train_loss_z"][0])
    with pytest.raises(ValueError):
        train_gnn(dec, stream, val, max_epochs=1, batch_size=64, save_dir=str(tmp_path), class_weighting="balanced")
