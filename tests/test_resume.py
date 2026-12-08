"""
tests/test_resume.py

Resumable training (src/training/resume.py) and command-line config overrides.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from src.training.streaming import StimStream, FixedNoise, RangeNoise
from src.training.dataset import SyndromeDataset, generate_dataset
from src.training.train_gnn import train_gnn
from src.decoders.gnn_decoder import DualChannelGNNDecoder

P = 0.001
PROTO = {"warmup_steps": 2, "min_epochs_frac": 1.0}


def _run(tmp, epochs, resume=False, max_hours=None, seed_model=0):
    torch.manual_seed(seed_model)
    dec = DualChannelGNNDecoder(3, P, hidden_dim=16, num_layers=2, heads=2)
    stream = StimStream(3, RangeNoise(P), shots_per_epoch=192, pool_size=4, mix=2, seed=5)
    val = SyndromeDataset(generate_dataset(3, P, num_shots=128, seed=9))
    hist = train_gnn(dec, stream, val, max_epochs=epochs, batch_size=64, save_dir=str(tmp), run_name="r",
                     use_amp=False, protocol=PROTO, resume=resume, max_hours=max_hours)
    return dec, hist


def test_resume_reproduces_uninterrupted_training(tmp_path):
    a, ha = _run(tmp_path / "a", 2)
    # interrupted: time budget 0 h stops after epoch 1, then resume to epoch 2
    _, h1 = _run(tmp_path / "b", 2, max_hours=0.0)
    assert h1["stopped_for_time"] and len(h1["train_loss_z"]) == 1
    assert os.path.exists(tmp_path / "b" / "r_last.pt")
    b, hb = _run(tmp_path / "b", 2, resume=True, seed_model=123)   # fresh init is overwritten by the state
    assert not hb["stopped_for_time"] and len(hb["train_loss_z"]) == 2
    assert hb["train_loss_z"] == pytest.approx(ha["train_loss_z"], rel=1e-5)
    for pa, pb in zip(a.gnn_z.parameters(), b.gnn_z.parameters()):
        assert torch.allclose(pa, pb, atol=1e-6)


def test_resume_without_state_starts_fresh(tmp_path):
    _, h = _run(tmp_path, 1, resume=True)
    assert len(h["train_loss_z"]) == 1


def test_config_overrides():
    from src.utils.config import load_config, apply_overrides
    from src.circuits.noise_model import get_default_noise_model
    cfg = load_config("configs/base_config.yaml")
    apply_overrides(cfg, ["gnn.num_layers=16", "training.stream.drift_types=[d2_hotspot]", "noise.model=uniform"])
    assert cfg["gnn"]["num_layers"] == 16 and cfg["training"]["stream"]["drift_types"] == ["d2_hotspot"]
    assert get_default_noise_model() == "uniform"
    with pytest.raises(ValueError):
        apply_overrides(cfg, ["no_equals_sign"])


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs a GPU")
def test_load_state_with_gpu_map_location(tmp_path):
    """Regression: map_location='cuda' moved the saved RNG state to
    the GPU and torch.set_rng_state raised 'RNG state must be a torch.ByteTensor'."""
    import torch
    from src.training.resume import save_state, load_state

    class Sel:
        best = best_epoch = stale = best_combined = best_combined_epoch = None

    lin = torch.nn.Linear(2, 2).cuda()
    path = str(tmp_path / "s_last.pt")
    save_state(path, 3, {"m": lin}, Sel(), {"loss": [1.0]})
    epoch, hist = load_state(path, {"m": lin}, Sel(), map_location="cuda")
    assert epoch == 3 and hist == {"loss": [1.0]}
