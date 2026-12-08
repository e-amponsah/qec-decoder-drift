"""
tests/test_decoder_fixes.py

Tests for the decoder fixes:
  * Transformer positional encoding v2 (raw-lattice sinusoids + learned
    per-detector embedding) and loading of v1 checkpoints
  * adjustable logit cutoff + raw-logit output (GNN, Transformer)
  * class weighting switch in the training loss
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.dataset import generate_dataset
from src.decoders.transformer_decoder import DualChannelTransformerDecoder
from src.decoders.gnn_decoder import DualChannelGNNDecoder

SMALL_TFM = dict(embed_dim=32, num_heads=2, num_layers=2, ffn_dim=64, device="cpu")


@pytest.fixture(scope="module")
def data():
    return generate_dataset(3, 0.001, num_shots=64, seed=0)


class TestTransformerPositionalEncoding:

    def test_v2_is_default_and_has_detector_embedding(self):
        dec = DualChannelTransformerDecoder(distance=3, p_train=0.001, **SMALL_TFM)
        assert dec.pos_encoding == "v2"
        assert hasattr(dec.transformer_z, "detector_embed")
        assert dec.transformer_z.detector_embed.weight.shape[0] == dec.num_detectors_z + 1

    def test_v2_distinguishes_detectors(self):
        # Positional encodings of different detectors must differ substantially
        dec = DualChannelTransformerDecoder(distance=3, p_train=0.001, **SMALL_TFM)
        m = dec.transformer_z
        with torch.no_grad():
            pe = m.pos_encoder(m.full_coords)[1:]  # sinusoidal part only, detectors
        d = torch.cdist(pe, pe)
        off_diag = d[~torch.eye(len(pe), dtype=bool)]
        assert off_diag.min() > 1e-3

    def test_v1_checkpoint_loads_into_default_decoder(self, tmp_path, data):
        old = DualChannelTransformerDecoder(distance=3, p_train=0.001, pos_encoding="v1", **SMALL_TFM)
        pz, px = tmp_path / "z.pt", tmp_path / "x.pt"
        old.save(str(pz), str(px))
        new = DualChannelTransformerDecoder(distance=3, p_train=0.001, **SMALL_TFM)  # v2 by default
        new.load(str(pz), str(px))
        assert new.pos_encoding == "v1"
        a = old.predict_logits_batch(data["syndromes_z"], data["syndromes_x"])
        b = new.predict_logits_batch(data["syndromes_z"], data["syndromes_x"])
        np.testing.assert_allclose(a[0], b[0], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(a[1], b[1], rtol=1e-5, atol=1e-5)

    def test_v2_checkpoint_roundtrip(self, tmp_path, data):
        a = DualChannelTransformerDecoder(distance=3, p_train=0.001, **SMALL_TFM)
        pz, px = tmp_path / "z.pt", tmp_path / "x.pt"
        a.save(str(pz), str(px))
        b = DualChannelTransformerDecoder(distance=3, p_train=0.001, **SMALL_TFM)
        b.load(str(pz), str(px))
        assert b.pos_encoding == "v2"
        np.testing.assert_allclose(
            a.predict_logits_batch(data["syndromes_z"], data["syndromes_x"])[0],
            b.predict_logits_batch(data["syndromes_z"], data["syndromes_x"])[0], rtol=1e-5, atol=1e-5)


class TestLogitThreshold:

    @pytest.mark.parametrize("kind", ["transformer", "gnn"])
    def test_threshold_controls_predictions(self, kind, data):
        if kind == "transformer":
            dec = DualChannelTransformerDecoder(distance=3, p_train=0.001, **SMALL_TFM)
        else:
            dec = DualChannelGNNDecoder(distance=3, p_train=0.001, hidden_dim=16, num_layers=2, heads=1, device="cpu")
        lz, lx = dec.predict_logits_batch(data["syndromes_z"], data["syndromes_x"])
        assert lz.shape == (64,) and lx.shape == (64,)
        dec.logit_threshold = 1e9
        pz, px = dec.predict_batch(data["syndromes_z"], data["syndromes_x"])
        assert pz.sum() == 0 and px.sum() == 0
        dec.logit_threshold = -1e9
        pz, px = dec.predict_batch(data["syndromes_z"], data["syndromes_x"])
        assert pz.sum() == 64 and px.sum() == 64
        dec.logit_threshold = 0.0
        pz, _ = dec.predict_batch(data["syndromes_z"], data["syndromes_x"])
        np.testing.assert_array_equal(pz, (lz > 0).astype(int))


class TestClassWeighting:

    def test_invalid_class_weighting_rejected(self, tmp_path):
        from src.training.train_gnn import train_gnn
        from src.training.dataset import SyndromeDataset
        ds = SyndromeDataset(generate_dataset(3, 0.001, num_shots=32, seed=1))
        dec = DualChannelGNNDecoder(distance=3, p_train=0.001, hidden_dim=16, num_layers=2, heads=1, device="cpu")
        with pytest.raises(ValueError):
            train_gnn(dec, ds, ds, max_epochs=1, class_weighting="bogus", save_dir=str(tmp_path), use_amp=False)
