"""Tests for the shared training protocol (src/training/protocol.py)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.protocol import build_scheduler, build_ema, ema_weights, ChannelSelector


def _opt(lr=1.0):
    p = torch.nn.Parameter(torch.zeros(1))
    return torch.optim.SGD([p], lr=lr)


class TestScheduler:
    def test_warmup_then_cosine(self):
        opt = _opt(1.0)
        sch = build_scheduler(opt, total_steps=100, warmup_steps=10, eta_min_ratio=0.01)
        lrs = []
        for _ in range(100):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step(); sch.step()
        assert lrs[0] == pytest.approx(0.1)          # 1/10 of peak at step 0
        assert lrs[9] == pytest.approx(1.0)          # peak at end of warm-up
        assert lrs[-1] < 0.05                        # decayed near eta_min
        assert all(a >= b - 1e-12 for a, b in zip(lrs[10:], lrs[11:]))  # monotone after warm-up

    def test_no_warmup(self):
        opt = _opt(1.0)
        build_scheduler(opt, total_steps=50, warmup_steps=0, eta_min_ratio=0.01)
        assert opt.param_groups[0]["lr"] == pytest.approx(1.0)


class TestEMA:
    def test_ema_swap_and_restore(self):
        m = torch.nn.Linear(2, 1)
        ema = build_ema(m, 0.5)
        with torch.no_grad():
            m.weight.fill_(1.0)
        ema.update_parameters(m)
        with torch.no_grad():
            m.weight.fill_(3.0)
        ema.update_parameters(m)                     # EMA weight now between 1 and 3
        with ema_weights([(m, ema)]):
            inside = m.weight.detach().clone()
        assert torch.all(inside < 3.0) and torch.all(inside >= 1.0)
        assert torch.all(m.weight == 3.0)            # training weights restored

    def test_ema_off(self):
        assert build_ema(torch.nn.Linear(2, 1), 0) is None


class TestChannelSelector:
    def _sel(self, tmp_path, per_channel=True, patience=2, min_epochs=0):
        models = {"z": torch.nn.Linear(1, 1), "x": torch.nn.Linear(1, 1)}
        paths = {ch: str(tmp_path / f"{ch}.pt") for ch in models}
        return ChannelSelector(models, paths, patience=patience, min_epochs=min_epochs, per_channel=per_channel)

    def test_per_channel_keeps_each_best(self, tmp_path):
        s = self._sel(tmp_path)
        s.update(1, {"z": 0.010, "x": 0.020}, 0.03)
        s.update(2, {"z": 0.012, "x": 0.015}, 0.027)   # only X improves
        assert s.best_epoch == {"z": 1, "x": 2}

    def test_combined_mode_matches_v1(self, tmp_path):
        s = self._sel(tmp_path, per_channel=False)
        s.update(1, {"z": 0.010, "x": 0.020}, 0.0298)
        s.update(2, {"z": 0.012, "x": 0.015}, 0.0268)  # combined improves -> both saved at 2
        assert s.best_epoch == {"z": 2, "x": 2}

    def test_stops_only_when_both_stale_and_after_min_epochs(self, tmp_path):
        s = self._sel(tmp_path, patience=2, min_epochs=5)
        s.update(1, {"z": 0.01, "x": 0.01}, 0.02)
        for e in (2, 3, 4):
            s.update(e, {"z": 0.02, "x": 0.02}, 0.04)
        assert not s.should_stop(4)                    # before min_epochs
        s.update(5, {"z": 0.02, "x": 0.02}, 0.04)
        assert s.should_stop(5)

    def test_one_channel_improving_keeps_training(self, tmp_path):
        s = self._sel(tmp_path, patience=2)
        s.update(1, {"z": 0.01, "x": 0.03}, 0.04)
        s.update(2, {"z": 0.02, "x": 0.02}, 0.04)
        s.update(3, {"z": 0.02, "x": 0.015}, 0.035)
        assert not s.should_stop(3)                    # X still improving


@pytest.mark.parametrize("kind", ["gnn", "transformer"])
def test_one_epoch_training_with_protocol(kind, tmp_path):
    from src.training.dataset import generate_dataset, SyndromeDataset
    from src.training.train_gnn import train_gnn, train_transformer
    ds = SyndromeDataset(generate_dataset(3, 0.001, num_shots=128, seed=3))
    proto = dict(warmup_steps=2, ema_decay=0.9, per_channel_best=True, min_epochs_frac=0.0, eta_min_ratio=0.01)
    if kind == "gnn":
        from src.decoders.gnn_decoder import DualChannelGNNDecoder
        dec = DualChannelGNNDecoder(distance=3, p_train=0.001, hidden_dim=16, num_layers=2, heads=1, device="cpu")
        hist = train_gnn(dec, ds, ds, max_epochs=1, batch_size=32, save_dir=str(tmp_path), run_name="g", use_amp=False, protocol=proto)
    else:
        from src.decoders.transformer_decoder import DualChannelTransformerDecoder
        dec = DualChannelTransformerDecoder(distance=3, p_train=0.001, embed_dim=32, num_heads=2, num_layers=1, ffn_dim=64, device="cpu")
        hist = train_transformer(dec, ds, ds, max_epochs=1, batch_size=32, save_dir=str(tmp_path), run_name="t", use_amp=False, protocol=proto)
    assert os.path.exists(tmp_path / f"{'g' if kind == 'gnn' else 't'}_best_z.pt")
    assert hist["best_epoch_z"] == 1 and hist["best_epoch_x"] == 1
