"""
src/decoders/transformer_decoder.py

Transformer-based decoder for surface codes.

Architecture:
  Treats each detector as a token in a sequence. Uses multi-head
  self-attention to model long-range correlations between detector
  firings across space and time.

  Input:  syndrome vector (D detectors) -> D tokens of dim 1
  Embedding: linear projection 1 -> embed_dim, PLUS a coordinate-based
             positional encoding (see CoordinatePositionalEncoding below)
  Transformer encoder: num_layers x (self-attention + FFN)
  Pooling: CLS token (prepended learned token aggregates global info)
  Head: embed_dim -> 1 logit for logical flip probability

  We use one Transformer per error channel (Z and X), matching the GNN
  approach for a fair comparison.

Positional encoding:
  An embedding indexed by each detector's position in the syndrome vector
  carries no information about where a detector sits on the code. Instead,
  each detector's real (x, y) grid position is encoded with a
  standard 2D sinusoidal positional encoding, exactly like the one used in
  vision transformers, so the attention mechanism can learn to weigh nearby
  detectors differently from distant ones based on true physical distance.
  A third sinusoidal component over the round index t is concatenated on
  top, since surface code decoding is fundamentally a spacetime problem
  (the same physical stabilizer measured at different rounds needs to be
  distinguishable) -- dropping it would make different rounds of the same
  stabilizer indistinguishable to the model.

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional

from src.circuits.surface_code import build_both_basis_circuits, get_detector_coordinates


# ─── Coordinate-based Positional Encoding ─────────────────────────────────────

class CoordinatePositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding driven by real (x, y, t) coordinates
    instead of an arbitrary sequence index. For each of the 3 axes, a
    standard "Attention Is All You Need"-style sinusoidal encoding is
    computed at that axis's coordinate value, and the three per-axis
    encodings are concatenated and linearly projected to embed_dim. This
    is a 2D (x, y) grid encoding for the code's physical layout, extended
    with a third axis for the measurement round t.

    The projection makes this robust to any embed_dim (it does not need to
    be exactly divisible across axes) and gives the model a learned way to
    combine the three axes rather than a fixed concatenation.
    """

    def __init__(self, embed_dim: int, num_axes: int = 3, max_freq: float = 10000.0):
        super().__init__()
        self.num_axes = num_axes
        # Per-axis raw sinusoidal dim, must be even (sin/cos pairs).
        per_axis_dim = max(2, embed_dim // num_axes)
        per_axis_dim -= per_axis_dim % 2
        self.per_axis_dim = per_axis_dim
        half = per_axis_dim // 2

        freq = 1.0 / (max_freq ** (torch.arange(half, dtype=torch.float32) / half))
        self.register_buffer("freq", freq)  # (half,)
        self.proj = nn.Linear(per_axis_dim * num_axes, embed_dim)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            coords: (N, num_axes) float tensor of normalized coordinates.

        Returns:
            (N, embed_dim) positional encoding.
        """
        feats = []
        for a in range(self.num_axes):
            pos = coords[:, a : a + 1]  # (N, 1)
            angles = pos * self.freq.unsqueeze(0)  # (N, half)
            feats.append(torch.sin(angles))
            feats.append(torch.cos(angles))
        enc = torch.cat(feats, dim=-1)  # (N, per_axis_dim * num_axes)
        return self.proj(enc)


# ─── Transformer Architecture ─────────────────────────────────────────────────

class TransformerDecoder(nn.Module):
    """
    Transformer-based decoder for one error channel.

    Each detector is treated as a token, positioned via
    CoordinatePositionalEncoding using its real (x, y, t) location on the
    code. A prepended CLS token (given a fixed zero "position", i.e. no
    physical location) aggregates global syndrome information for the
    final binary prediction.

    Architecture:
        CLS token + coordinate-based positional embedding
        Linear input projection: 1 -> embed_dim
        nn.TransformerEncoder: num_layers x (MultiHeadAttention + FFN)
        CLS token head: embed_dim -> hidden -> 1
    """

    def __init__(
        self,
        num_detectors: int,
        coords_norm: torch.Tensor,
        embed_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 6,
        ffn_dim: int = 384,
        dropout: float = 0.1,
        pos_mode: str = "v2",
    ):
        super().__init__()
        self.num_detectors = num_detectors
        self.embed_dim = embed_dim
        # Positional encoding version:
        #   v1 -- sinusoids over coordinates normalised to [0, 1] (nearly
        #         position-blind: the fastest frequency turns < 1 rad across the
        #         whole code). Legacy option.
        #   v2 -- sinusoids over the raw lattice coordinates (integer scale, so
        #         adjacent detectors differ by ~1 rad at the top frequency) PLUS a
        #         learned per-detector embedding (exact identity of each detector).
        if pos_mode not in ("v1", "v2"):
            raise ValueError(f"pos_mode must be 'v1' or 'v2', got {pos_mode!r}")
        self.pos_mode = pos_mode

        # CLS token (learned global summary token, prepended to sequence).
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        # Coordinates for [CLS, detector_0, detector_1, ...]; CLS gets (0,0,0).
        cls_coord = torch.zeros(1, coords_norm.shape[1])
        full_coords = torch.cat([cls_coord, coords_norm], dim=0)  # (D+1, 3)
        self.register_buffer("full_coords", full_coords)
        if pos_mode == "v1":
            self.pos_encoder = CoordinatePositionalEncoding(embed_dim, num_axes=coords_norm.shape[1])
        else:
            self.pos_encoder = CoordinatePositionalEncoding(embed_dim, num_axes=coords_norm.shape[1], max_freq=100.0)
            self.detector_embed = nn.Embedding(num_detectors + 1, embed_dim)  # row 0 = CLS
            nn.init.normal_(self.detector_embed.weight, std=0.02)

        # Input projection: scalar (0/1) -> embedding.
        self.input_proj = nn.Linear(1, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-LayerNorm (more stable training)
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(self, syndrome: torch.Tensor) -> torch.Tensor:
        """
        Args:
            syndrome: (batch, num_detectors) float32 -- 0/1 detector firings

        Returns:
            logits: (batch, 1) -- logit for logical flip probability
        """
        B = syndrome.shape[0]

        x = self.input_proj(syndrome.unsqueeze(-1))  # (B, D, embed_dim)

        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        x = torch.cat([cls, x], dim=1)          # (B, D+1, embed_dim)

        pos_emb = self.pos_encoder(self.full_coords)  # (D+1, embed_dim)
        if self.pos_mode == "v2":
            pos_emb = pos_emb + self.detector_embed.weight
        x = x + pos_emb.unsqueeze(0)

        x = self.transformer(x)                 # (B, D+1, embed_dim)
        cls_out = x[:, 0, :]                     # (B, embed_dim)

        return self.head(cls_out)                # (B, 1)


class DualChannelTransformerDecoder:
    """
    Manages two TransformerDecoder instances -- one per error channel.

    Z-channel: decodes X errors, predicts logical Z flips
    X-channel: decodes Z errors, predicts logical X flips
    """

    def __init__(
        self,
        distance: int,
        p_train: float,
        embed_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 6,
        ffn_dim: int = 384,
        dropout: float = 0.1,
        device: str = "cpu",
        pos_encoding: str = "v2",
    ):
        self.distance = distance
        self.p_train = p_train
        self.device = torch.device(device)
        self._model_kwargs = dict(embed_dim=embed_dim, num_heads=num_heads, num_layers=num_layers,
                                  ffn_dim=ffn_dim, dropout=dropout)

        circuit_z, circuit_x = build_both_basis_circuits(distance, p_train)
        self.num_detectors_z = circuit_z.num_detectors
        self.num_detectors_x = circuit_x.num_detectors

        coords_z = get_detector_coordinates(circuit_z)
        coords_x = get_detector_coordinates(circuit_x)
        # Both coordinate versions are kept so the models can be rebuilt
        # (e.g. when loading a v1 checkpoint).
        self._coords = {
            "v1": (self._normalize(coords_z), self._normalize(coords_x)),
            "v2": (torch.tensor(coords_z, dtype=torch.float32), torch.tensor(coords_x, dtype=torch.float32)),
        }
        self.pos_encoding = pos_encoding
        coords_z_norm, coords_x_norm = self._coords[pos_encoding]

        self.transformer_z = TransformerDecoder(
            num_detectors=self.num_detectors_z,
            coords_norm=coords_z_norm,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            ffn_dim=ffn_dim,
            dropout=dropout,
            pos_mode=pos_encoding,
        ).to(self.device)

        self.transformer_x = TransformerDecoder(
            num_detectors=self.num_detectors_x,
            coords_norm=coords_x_norm,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            ffn_dim=ffn_dim,
            dropout=dropout,
            pos_mode=pos_encoding,
        ).to(self.device)

        total_params = (
            sum(p.numel() for p in self.transformer_z.parameters()) +
            sum(p.numel() for p in self.transformer_x.parameters())
        )
        print(
            f"DualChannelTransformerDecoder | d={distance} | p_train={p_train:.4f} | "
            f"embed_dim={embed_dim} | heads={num_heads} | layers={num_layers} | "
            f"pos={pos_encoding} | params={total_params:,}"
        )

    @staticmethod
    def _normalize(coords: np.ndarray) -> torch.Tensor:
        coord_max = coords.max(axis=0)
        coord_max = np.where(coord_max == 0, 1.0, coord_max)
        return torch.tensor(coords / coord_max, dtype=torch.float32)

    def predict_batch(
        self,
        syndromes_z: np.ndarray,
        syndromes_x: np.ndarray,
        batch_size: int = 64,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run inference for both channels."""
        self.transformer_z.eval()
        self.transformer_x.eval()

        pred_z = self._predict_channel(self.transformer_z, syndromes_z, batch_size)
        pred_x = self._predict_channel(self.transformer_x, syndromes_x, batch_size)

        return pred_z, pred_x

    # Decision cutoff on the raw logit (see the GNN decoder for the rationale).
    logit_threshold: float = 0.0

    def _channel_logits(
        self,
        model: TransformerDecoder,
        syndromes: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        all_logits = []
        n = len(syndromes)
        with torch.no_grad():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                x = torch.tensor(
                    syndromes[start:end].astype(np.float32),
                    device=self.device,
                )
                logits = model(x).float().squeeze(1)
                all_logits.append(logits.cpu().numpy())
        return np.concatenate(all_logits)

    def predict_logits_batch(
        self,
        syndromes_z: np.ndarray,
        syndromes_x: np.ndarray,
        batch_size: int = 64,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Raw logits for both channels (for threshold / calibration diagnostics)."""
        self.transformer_z.eval()
        self.transformer_x.eval()
        return (
            self._channel_logits(self.transformer_z, syndromes_z, batch_size),
            self._channel_logits(self.transformer_x, syndromes_x, batch_size),
        )

    def _predict_channel(
        self,
        model: TransformerDecoder,
        syndromes: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        logits = self._channel_logits(model, syndromes, batch_size)
        return (logits > self.logit_threshold).astype(np.int64)

    def evaluate(
        self,
        syndromes_z: np.ndarray,
        observables_z: np.ndarray,
        syndromes_x: np.ndarray,
        observables_x: np.ndarray,
        batch_size: int = 64,
    ) -> dict:
        pred_z, pred_x = self.predict_batch(syndromes_z, syndromes_x, batch_size)

        obs_z = observables_z.squeeze(-1).astype(int)
        obs_x = observables_x.squeeze(-1).astype(int)

        n_errors_z = int(np.sum(pred_z != obs_z))
        n_errors_x = int(np.sum(pred_x != obs_x))
        n_shots = len(syndromes_z)

        ler_z = n_errors_z / n_shots
        ler_x = n_errors_x / n_shots
        ler_combined = 1.0 - (1.0 - ler_z) * (1.0 - ler_x)

        return {
            "ler_z": ler_z,
            "ler_x": ler_x,
            "ler_combined": ler_combined,
            "n_errors_z": n_errors_z,
            "n_errors_x": n_errors_x,
            "n_shots": n_shots,
            # Fraction of shots where the decoder predicts a logical flip.
            # 0.0 or 1.0 means a constant predictor (see src/evaluation/sanity.py).
            "pred_one_frac_z": float(np.mean(pred_z)),
            "pred_one_frac_x": float(np.mean(pred_x)),
        }

    def save(self, path_z: str, path_x: str) -> None:
        torch.save(self.transformer_z.state_dict(), path_z)
        torch.save(self.transformer_x.state_dict(), path_x)
        print(f"  Saved Transformer-Z → {path_z}")
        print(f"  Saved Transformer-X → {path_x}")

    def load(self, path_z: str, path_x: str) -> None:
        sd_z = torch.load(path_z, map_location=self.device)
        sd_x = torch.load(path_x, map_location=self.device)
        legacy = "detector_embed.weight" not in sd_z
        if legacy and self.pos_encoding != "v1":
            print("  [info] v1 Transformer checkpoint (old positional encoding): rebuilding with pos=v1 to load it")
            self.pos_encoding = "v1"
            cz, cx = self._coords["v1"]
            self.transformer_z = TransformerDecoder(self.num_detectors_z, cz, pos_mode="v1", **self._model_kwargs).to(self.device)
            self.transformer_x = TransformerDecoder(self.num_detectors_x, cx, pos_mode="v1", **self._model_kwargs).to(self.device)
        self.transformer_z.load_state_dict(sd_z)
        self.transformer_x.load_state_dict(sd_x)
        print(f"  Loaded Transformer-Z ← {path_z}")
        print(f"  Loaded Transformer-X ← {path_x}")
