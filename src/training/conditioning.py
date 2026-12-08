"""
src/training/conditioning.py

Noise-conditioned training: every training shot is decoded with the
edge-probability features of the noise model it came from, so the GNN learns
to USE calibration information (the frozen GNN ignores it: calibration probe).

    stream = StimStream(d, RangeNoise(...), with_spec=True)
    cond = PoolConditioner(decoder, stream, source="mixed", calib_shots=(1e3, 1e4))
    train_gnn(decoder, stream, val, conditioner=cond, ...)

After each refresh of the stream's noise-model pool, the conditioner computes
one feature row per pool member and basis, aligned with the decoder's graph
edges. The training loop picks rows by each shot's pool index.

Where the per-member probabilities come from (`source`):
    true       the member's own detector error model (perfect calibration)
    estimated  re-estimated from N calibration shots of that member with the
               same pairwise estimator and prior as AdaptiveMWPMDecoder
               (N drawn from calib_shots) - what deployment will have
    mixed      each member is 'true' or 'estimated' with probability 1/2
The graph structure stays the training model's: mechanisms it cannot express
(new edges, e.g. drift D6) are dropped, exactly as at evaluation time.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from src.circuits.noise_model import build_both_bases
from src.circuits.surface_code import get_detector_error_model
from src.decoders.gnn_decoder import edge_feature


class PoolConditioner:
    SOURCES = ("true", "estimated", "mixed")

    def __init__(self, decoder, stream, source: str = "mixed", calib_shots: Sequence[float] = (1e3, 1e4),
                 n0: float = 1e3, seed: int = 0):
        if source not in self.SOURCES:
            raise ValueError(f"source must be one of {self.SOURCES}")
        if not stream.with_spec:
            raise ValueError("the stream must be built with with_spec=True")
        self.decoder, self.stream, self.source = decoder, stream, source
        self.calib_shots = [int(n) for n in calib_shots]
        self.n0 = float(n0)
        self.rng = np.random.default_rng(seed)
        self.feats = {}                          # basis -> (n_pool, n_edges) float32 tensor
        self.kinds = []                          # per pool member: "true" or "estimated:N"
        self._adaptive = None
        stream.on_refresh.append(self.refresh)

    def _adaptive_decoder(self):
        if self._adaptive is None:
            from src.decoders.adaptive_mwpm import AdaptiveMWPMDecoder
            self._adaptive = AdaptiveMWPMDecoder(self.decoder.distance, self.decoder.p_train, n0=self.n0,
                                                 rounds=self.stream.rounds)
        return self._adaptive

    def member_probs(self, spec, use_true: bool, seed: int):
        """(probs_z, probs_x, kind) aligned with the decoder graph, for one noise model."""
        cz, cx = build_both_bases(self.decoder.distance, spec, self.stream.rounds)
        if use_true:
            return (self.decoder.graph_edge_probs(get_detector_error_model(cz), "z"),
                    self.decoder.graph_edge_probs(get_detector_error_model(cx), "x"), "true")
        N = int(self.rng.choice(self.calib_shots))
        ad = self._adaptive_decoder()
        out = []
        for b, c, s in (("z", cz, seed), ("x", cx, seed + 1)):
            dets = c.compile_detector_sampler(seed=s).sample(N)
            est = ad.edge_prob_dict(b, ad.calibrated_probs(dets, b))
            out.append(np.array([est.get(k, 1e-9) for k in self.decoder.edge_key_list(b)], dtype=np.float32))
        return out[0], out[1], f"estimated:{N}"

    def refresh(self, stream) -> None:
        rows_z, rows_x, self.kinds = [], [], []
        for spec in stream.pool:
            use_true = self.source == "true" or (self.source == "mixed" and self.rng.random() < 0.5)
            pz, px, kind = self.member_probs(spec, use_true, int(self.rng.integers(0, 2**31)))
            rows_z.append(edge_feature(pz, self.decoder.prob_feature))
            rows_x.append(edge_feature(px, self.decoder.prob_feature))
            self.kinds.append(kind)
        self.feats = {"z": torch.from_numpy(np.stack(rows_z)), "x": torch.from_numpy(np.stack(rows_x))}

    def batch_features(self, basis: str, spec_idx: torch.Tensor) -> torch.Tensor:
        return self.feats[basis][spec_idx.long()]
