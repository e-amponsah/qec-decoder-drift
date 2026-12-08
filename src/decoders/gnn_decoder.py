"""
src/decoders/gnn_decoder.py

Graph Neural Network (GNN) decoder for surface codes.

Architecture:
  The GNN operates directly on the shared decoder graph built by
  src/circuits/surface_code.py::build_decoder_graph() from Stim's Detector
  Error Model (DEM). Each detector is a node, plus one virtual boundary
  node; each decomposed error mechanism is an edge.

  Node features (5): [fired (0/1), x_norm, y_norm, t_norm, is_boundary_node]
    The normalized (x, y, t) coordinates make the graph genuinely topology
    aware: two detectors that are geometrically close sit close together in
    feature space even before any message passing happens, and the model
    can tell, from the coordinates alone, whether it is looking at a
    boundary region of the code.

  Edge features (5): [probability, is_space, is_time, is_diagonal, is_boundary]
    Space edges connect detectors at the same round (t) that differ in
    position -- a data-qubit error. Time edges connect the same position at
    consecutive rounds -- a measurement error. Diagonal edges differ in both
    -- correlated/hook errors from two-qubit gates. Boundary edges connect a
    detector to the virtual boundary node. This is exactly the same edge
    typing PyMatching's own matching graph relies on; without it, a plain
    conv layer (e.g. SAGEConv) cannot even see the edge weights or types at
    all, only which nodes are connected.

  Message passing uses GATv2Conv (edge-conditioned, multi-head graph
  attention), which consumes edge_attr directly. num_layers
  defaults to 8 so information can propagate across a full distance-7 code
  (whose detector graph and its diameter are the largest of the three
  distances this benchmark uses).

  Output: two logits (P(logical_Z_flip), P(logical_X_flip)), one per
  channel-specific model instance (Z-memory and X-memory each get their own
  GNNDecoder, as before).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool
from torch_geometric.data import Data, Batch
import numpy as np
import stim
from typing import Tuple, Optional, List

from src.circuits.surface_code import (
    build_both_basis_circuits,
    get_detector_error_model,
    get_detector_coordinates,
    build_decoder_graph,
    deduplicate_decoder_graph,
    NUM_EDGE_TYPES,
)

NODE_FEATURE_DIM = 5   # [fired, x_norm, y_norm, t_norm, is_boundary]
EDGE_FEATURE_DIM = 1 + NUM_EDGE_TYPES  # [prob, one-hot edge type]


# ─── Detector Graph Builder ───────────────────────────────────────────────────

PROB_FEATURES = ("raw", "logw")


def edge_feature(prob, prob_feature: str = "raw"):
    """
    Edge-probability input feature.
      raw:  p itself (~1e-4..1e-2). Original models; a network trained at one
            noise point learns to ignore it (calibration probe).
      logw: matching weight ln((1-p)/p) / 10 (~0.4..1.2), the scale on which
            calibration changes are visible. Used by noise-conditioned models.
    Works on numpy arrays and torch tensors.
    """
    if prob_feature == "raw":
        return prob
    if prob_feature == "logw":
        if torch.is_tensor(prob):
            p = prob.clamp(1e-9, 0.5)
            return torch.log((1 - p) / p) / 10.0
        p = np.clip(np.asarray(prob, dtype=np.float64), 1e-9, 0.5)
        return (np.log((1 - p) / p) / 10.0).astype(np.float32)
    raise ValueError(f"prob_feature must be one of {PROB_FEATURES}, got {prob_feature!r}")


def _precompute_graph_tensors(decoder_graph: dict, prob_feature: str = "raw") -> dict:
    """
    Build the static (per-shot-independent) parts of the PyG graph once per
    decoder: edge_index, edge_attr, and normalized node coordinates. These
    are identical for every shot decoded with this DEM, so recomputing them
    per shot is pure waste.
    """
    num_detectors = decoder_graph["num_detectors"]
    num_nodes = num_detectors + 1  # + virtual boundary node

    src = decoder_graph["edge_src"]
    dst = decoder_graph["edge_dst"]
    prob = decoder_graph["edge_prob"]
    etype = decoder_graph["edge_type"]

    if len(src) > 0:
        # Undirected: each edge is added in both directions.
        full_src = np.concatenate([src, dst])
        full_dst = np.concatenate([dst, src])
        feat = edge_feature(prob, prob_feature)
        full_prob = np.concatenate([feat, feat])
        full_type = np.concatenate([etype, etype])

        edge_index = torch.tensor(np.stack([full_src, full_dst]), dtype=torch.long)
        type_onehot = F.one_hot(
            torch.tensor(full_type, dtype=torch.long), num_classes=NUM_EDGE_TYPES
        ).float()
        edge_attr = torch.cat(
            [torch.tensor(full_prob, dtype=torch.float32).unsqueeze(1), type_onehot], dim=1
        )
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, EDGE_FEATURE_DIM), dtype=torch.float32)

    coords = decoder_graph["coords"]  # (num_detectors, 3)
    coord_max = coords.max(axis=0)
    coord_max = np.where(coord_max == 0, 1.0, coord_max)
    coords_norm = coords / coord_max

    return {
        "num_detectors": num_detectors,
        "num_nodes": num_nodes,
        "num_edges": len(src),
        "prob_feature": prob_feature,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "coords_norm": torch.tensor(coords_norm, dtype=torch.float32),
    }


def dem_to_graph(
    graph_tensors: dict,
    syndromes: np.ndarray,
) -> List[Data]:
    """
    Convert a batch of syndrome observations into a list of PyG Data objects,
    reusing the static graph structure precomputed by
    _precompute_graph_tensors() and only varying the per-shot "fired" bit.

    Args:
        graph_tensors: output of _precompute_graph_tensors().
        syndromes:     bool array (N, num_detectors) -- which detectors fired.

    Returns:
        List of N PyG Data objects, one per shot.
    """
    num_detectors = graph_tensors["num_detectors"]
    num_nodes = graph_tensors["num_nodes"]
    edge_index = graph_tensors["edge_index"]
    edge_attr = graph_tensors["edge_attr"]
    coords_norm = graph_tensors["coords_norm"]

    data_list = []
    for i in range(len(syndromes)):
        node_features = torch.zeros((num_nodes, NODE_FEATURE_DIM), dtype=torch.float32)
        node_features[:num_detectors, 0] = torch.from_numpy(syndromes[i].astype(np.float32))
        node_features[:num_detectors, 1:4] = coords_norm
        node_features[num_detectors, 4] = 1.0  # boundary node flag

        data = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            num_nodes=num_nodes,
        )
        data_list.append(data)

    return data_list


# ─── GNN Architecture ─────────────────────────────────────────────────────────

class GraphBatch:
    """
    Minimal stand-in for a torch_geometric Batch with exactly the fields
    GNNDecoder.forward uses (x, edge_index, edge_attr, batch). Built by
    make_graph_batch() in one vectorised step instead of one PyG Data object
    per shot.
    """

    def __init__(self, x, edge_index, edge_attr, batch, num_graphs):
        self.x, self.edge_index, self.edge_attr, self.batch = x, edge_index, edge_attr, batch
        self.num_graphs = num_graphs

    def to(self, device):
        return GraphBatch(self.x.to(device), self.edge_index.to(device), self.edge_attr.to(device),
                          self.batch.to(device), self.num_graphs)


def _device_cache(graph_tensors: dict, device: torch.device) -> dict:
    """Static graph tensors copied to `device` once and cached on the dict."""
    key = f"_cache_{device}"
    if key not in graph_tensors:
        graph_tensors[key] = {
            "edge_index": graph_tensors["edge_index"].to(device),
            "edge_attr": graph_tensors["edge_attr"].to(device),
            "coords_norm": graph_tensors["coords_norm"].to(device),
        }
    return graph_tensors[key]


def make_graph_batch(graph_tensors: dict, syndromes, device=None, edge_feat=None) -> GraphBatch:
    """
    Vectorised replacement for dem_to_graph() + Batch.from_data_list().

    Every shot shares the same graph structure; only the "fired" node feature
    changes. So the batch is built with tensor ops: node features stacked
    shot by shot, edge_index repeated with per-shot node offsets, edge_attr
    repeated. Node and edge ordering are identical to Batch.from_data_list,
    so the model output is unchanged (see tests/test_gnn_batching.py).

    Args:
        graph_tensors: output of _precompute_graph_tensors().
        syndromes:     (B, num_detectors) bool/0-1 array or tensor.
        device:        where to build the batch (default: CPU).
        edge_feat:     optional (B, num_edges) per-shot edge-probability FEATURES
                       (already transformed with edge_feature), one row per shot,
                       in the graph's undirected edge order. Used by
                       noise-conditioned training, where every shot can come from a
                       different noise model. Default: the graph's own features.
    """
    device = torch.device(device) if device is not None else torch.device("cpu")
    c = _device_cache(graph_tensors, device)
    n_det, n_nodes = graph_tensors["num_detectors"], graph_tensors["num_nodes"]
    syn = torch.as_tensor(np.asarray(syndromes) if not torch.is_tensor(syndromes) else syndromes)
    syn = syn.to(device=device, dtype=torch.float32)
    B = syn.shape[0]

    x = torch.zeros((B, n_nodes, NODE_FEATURE_DIM), dtype=torch.float32, device=device)
    x[:, :n_det, 0] = syn
    x[:, :n_det, 1:4] = c["coords_norm"]
    x[:, n_det, 4] = 1.0                      # boundary node flag
    x = x.reshape(B * n_nodes, NODE_FEATURE_DIM)

    E = c["edge_index"].shape[1]
    offsets = (torch.arange(B, device=device) * n_nodes).repeat_interleave(E)
    edge_index = c["edge_index"].repeat(1, B) + offsets.unsqueeze(0)
    edge_attr = c["edge_attr"].repeat(B, 1)
    if edge_feat is not None:
        f = torch.as_tensor(edge_feat, dtype=torch.float32).to(device)
        if f.shape != (B, graph_tensors["num_edges"]):
            raise ValueError(f"edge_feat must be (B, {graph_tensors['num_edges']}), got {tuple(f.shape)}")
        edge_attr = edge_attr.clone()
        edge_attr[:, 0] = torch.cat([f, f], dim=1).reshape(-1)     # both directions, shot-major
    batch = torch.arange(B, device=device).repeat_interleave(n_nodes)
    return GraphBatch(x, edge_index, edge_attr, batch, B)


class GNNDecoder(nn.Module):
    """
    Graph Neural Network decoder for one error channel (Z or X).

    Uses GATv2Conv (edge-conditioned multi-head graph attention) so both
    edge weight (error probability) and edge type (space/time/diagonal/
    boundary) actually participate in message passing, with residual
    connections and LayerNorm for stable deep training.

    Architecture:
        Input projection: node_input_dim -> hidden_dim
        GATv2Conv layers x num_layers, each with `heads` attention heads,
            edge_dim=EDGE_FEATURE_DIM, LayerNorm, GELU, dropout, residual
        Global mean pooling: graph-level representation
        MLP head: hidden_dim -> hidden_dim//2 -> 1
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 8,
        heads: int = 4,
        dropout: float = 0.1,
        node_input_dim: int = NODE_FEATURE_DIM,
        edge_input_dim: int = EDGE_FEATURE_DIM,
    ):
        super().__init__()
        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.heads = heads
        self.dropout = dropout

        self.input_proj = nn.Linear(node_input_dim, hidden_dim)

        per_head_dim = hidden_dim // heads
        self.convs = nn.ModuleList([
            GATv2Conv(
                hidden_dim, per_head_dim, heads=heads, concat=True,
                edge_dim=edge_input_dim, dropout=dropout, add_self_loops=True,
            )
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, data: Batch) -> torch.Tensor:
        """
        Args:
            data: PyG Batch of detector graphs (with edge_attr).

        Returns:
            logits: (batch_size, 1) -- logit for logical flip probability.
        """
        x = self.input_proj(data.x)  # (total_nodes, hidden_dim)

        for conv, norm in zip(self.convs, self.norms):
            residual = x
            x = conv(x, data.edge_index, edge_attr=data.edge_attr)
            x = norm(x)
            x = F.gelu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = x + residual

        x = global_mean_pool(x, data.batch)  # (batch_size, hidden_dim)
        return self.head(x)  # (batch_size, 1)


class DualChannelGNNDecoder:
    """
    Wrapper that manages two GNNDecoder instances -- one for each error channel.

    Handles:
      - Z-memory GNN: decodes X errors, predicts logical Z flips
      - X-memory GNN: decodes Z errors, predicts logical X flips
      - Shared decoder-graph construction (topology, edge types, coordinates)
      - Batch evaluation returning LER for both channels
    """

    def __init__(
        self,
        distance: int,
        p_train: float,
        hidden_dim: int = 128,
        num_layers: int = 8,
        heads: int = 4,
        dropout: float = 0.1,
        device: str = "cpu",
        prob_feature: str = "raw",
    ):
        if prob_feature not in PROB_FEATURES:
            raise ValueError(f"prob_feature must be one of {PROB_FEATURES}")
        self.prob_feature = prob_feature
        self.distance = distance
        self.p_train = p_train
        self.device = torch.device(device)

        circuit_z, circuit_x = build_both_basis_circuits(distance, p_train)
        dem_z = get_detector_error_model(circuit_z)
        dem_x = get_detector_error_model(circuit_x)
        coords_z = get_detector_coordinates(circuit_z)
        coords_x = get_detector_coordinates(circuit_x)

        # Deduplicate: many decomposed DEM edges connect the same detector
        # pair at different individual probabilities (see
        # deduplicate_decoder_graph's docstring). This can shrink the edge
        # count ~8x at distance 7, which matters a lot once PyG concatenates
        # every shot's edges together into one batch.
        self._coords_z, self._coords_x = coords_z, coords_x
        self.decoder_graph_z = deduplicate_decoder_graph(build_decoder_graph(dem_z, coords_z))
        self.decoder_graph_x = deduplicate_decoder_graph(build_decoder_graph(dem_x, coords_x))
        self._graph_tensors_z = _precompute_graph_tensors(self.decoder_graph_z, self.prob_feature)
        self._graph_tensors_x = _precompute_graph_tensors(self.decoder_graph_x, self.prob_feature)

        self.gnn_z = GNNDecoder(hidden_dim, num_layers, heads, dropout).to(self.device)
        self.gnn_x = GNNDecoder(hidden_dim, num_layers, heads, dropout).to(self.device)

        print(
            f"DualChannelGNNDecoder | d={distance} | p_train={p_train:.4f} | "
            f"hidden_dim={hidden_dim} | layers={num_layers} | heads={heads} | device={device}"
        )
        total_edges = len(self.decoder_graph_z["edge_src"]) + len(self.decoder_graph_x["edge_src"])
        total_params = sum(p.numel() for p in self.gnn_z.parameters()) * 2
        print(f"  Decoder graph edges (both channels): {total_edges:,}")
        print(f"  Total parameters: {total_params:,} (both channels)")

    # ─── Calibration information (calibration ladder) ────────────────────────────
    # The GNN reads each edge's error probability as an input feature, so new
    # calibration information can be given to a trained GNN without retraining
    # by rebuilding its input graph. Weights are untouched.

    def graph_edge_probs(self, dem, basis: str) -> np.ndarray:
        """Edge probabilities of `dem`, aligned with this decoder's CURRENT graph
        edges (same merge rule as the graph itself). Edges of the current graph
        that `dem` lacks get 1e-9; mechanisms of `dem` that the graph cannot
        express (new edges, e.g. drift D6) are dropped."""
        coords = self._coords_z if basis == "z" else self._coords_x
        other = deduplicate_decoder_graph(build_decoder_graph(dem, coords))
        nd = other["num_detectors"]
        key = lambda a, b: (a if b == nd else b, -1) if nd in (a, b) else (min(a, b), max(a, b))
        probs = {key(int(a), int(b)): float(p) for a, b, p in zip(other["edge_src"], other["edge_dst"], other["edge_prob"])}
        g = self.decoder_graph_z if basis == "z" else self.decoder_graph_x
        return np.array([probs.get(key(int(a), int(b)), 1e-9) for a, b in zip(g["edge_src"], g["edge_dst"])],
                        dtype=np.float32)

    def edge_key_list(self, basis: str) -> list:
        """[(i, j) or (i, -1)] for the current graph's edges, in feature order."""
        g = self.decoder_graph_z if basis == "z" else self.decoder_graph_x
        nd = g["num_detectors"]
        return [((int(a) if int(b) == nd else int(b), -1) if nd in (int(a), int(b)) else (min(int(a), int(b)), max(int(a), int(b))))
                for a, b in zip(g["edge_src"], g["edge_dst"])]

    def set_noise_model(self, dem_z, dem_x, keep_structure: bool = False) -> None:
        """Rebuild the input graphs from given DEMs, e.g. the true drifted device
        (the GNN's 'oracle-informed' rung). keep_structure=True keeps the current
        graph and only updates its edge probabilities (what a noise-conditioned
        model was trained on; new mechanisms such as D6 are then dropped)."""
        if keep_structure:
            for basis, dem in (("z", dem_z), ("x", dem_x)):
                g = dict(getattr(self, f"decoder_graph_{basis}"))
                g["edge_prob"] = self.graph_edge_probs(dem, basis)
                setattr(self, f"decoder_graph_{basis}", g)
                setattr(self, f"_graph_tensors_{basis}", _precompute_graph_tensors(g, self.prob_feature))
            return
        self.decoder_graph_z = deduplicate_decoder_graph(build_decoder_graph(dem_z, self._coords_z))
        self.decoder_graph_x = deduplicate_decoder_graph(build_decoder_graph(dem_x, self._coords_x))
        self._graph_tensors_z = _precompute_graph_tensors(self.decoder_graph_z, self.prob_feature)
        self._graph_tensors_x = _precompute_graph_tensors(self.decoder_graph_x, self.prob_feature)

    def set_edge_probs(self, probs_z: dict, probs_x: dict) -> None:
        """Keep the graph structure, replace edge probabilities.

        probs_*: {(i, j): p} for detector pairs (any order) and {(i, -1): p} for
        boundary edges, e.g. from AdaptiveMWPMDecoder.edge_prob_dict(). Edges not
        in the dict keep their current probability."""
        for basis, probs in (("z", probs_z), ("x", probs_x)):
            g = dict(getattr(self, f"decoder_graph_{basis}"))
            nd = g["num_detectors"]
            new = g["edge_prob"].copy()
            for k, (a, b) in enumerate(zip(g["edge_src"], g["edge_dst"])):
                a, b = int(a), int(b)
                key = (a if b == nd else b, -1) if nd in (a, b) else (min(a, b), max(a, b))
                if key in probs:
                    new[k] = probs[key]
            g["edge_prob"] = new.astype(np.float32)
            setattr(self, f"decoder_graph_{basis}", g)
            setattr(self, f"_graph_tensors_{basis}", _precompute_graph_tensors(g, self.prob_feature))

    def predict_batch(
        self,
        syndromes_z: np.ndarray,
        syndromes_x: np.ndarray,
        batch_size: int = 128,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run inference on a batch of syndromes (both channels).

        Args:
            syndromes_z: (N, D_z) bool
            syndromes_x: (N, D_x) bool
            batch_size:  Mini-batch size for graph batching.

        Returns:
            pred_z: (N,) int -- predicted logical Z flips
            pred_x: (N,) int -- predicted logical X flips
        """
        self.gnn_z.eval()
        self.gnn_x.eval()

        pred_z = self._predict_channel(self.gnn_z, self._graph_tensors_z, syndromes_z, batch_size)
        pred_x = self._predict_channel(self.gnn_x, self._graph_tensors_x, syndromes_x, batch_size)

        return pred_z, pred_x

    # Decision cutoff on the raw logit: predict "flip" when logit > logit_threshold.
    # 0.0 is the standard sigmoid(logit) > 0.5 rule (minimum-error decision for a
    # calibrated model). Exposed so diagnostics can test models trained with a
    # class-weighted loss, whose optimal cutoff is shifted.
    logit_threshold: float = 0.0

    def _channel_logits(
        self,
        model: GNNDecoder,
        graph_tensors: dict,
        syndromes: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        """Raw logits (N,) for a single channel."""
        all_logits = []
        n = len(syndromes)

        with torch.no_grad():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch_syndromes = syndromes[start:end]

                batch = make_graph_batch(graph_tensors, batch_syndromes, self.device)

                logits = model(batch).float().squeeze(1)  # (batch,)
                all_logits.append(logits.cpu().numpy())

        return np.concatenate(all_logits)

    def predict_logits_batch(
        self,
        syndromes_z: np.ndarray,
        syndromes_x: np.ndarray,
        batch_size: int = 128,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Raw logits for both channels (for threshold / calibration diagnostics)."""
        self.gnn_z.eval()
        self.gnn_x.eval()
        return (
            self._channel_logits(self.gnn_z, self._graph_tensors_z, syndromes_z, batch_size),
            self._channel_logits(self.gnn_x, self._graph_tensors_x, syndromes_x, batch_size),
        )

    def _predict_channel(
        self,
        model: GNNDecoder,
        graph_tensors: dict,
        syndromes: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        """Run inference for a single channel."""
        logits = self._channel_logits(model, graph_tensors, syndromes, batch_size)
        return (logits > self.logit_threshold).astype(np.int64)

    def evaluate(
        self,
        syndromes_z: np.ndarray,
        observables_z: np.ndarray,
        syndromes_x: np.ndarray,
        observables_x: np.ndarray,
        batch_size: int = 128,
    ) -> dict:
        """
        Evaluate GNN on test data. Returns LER statistics for both channels.
        """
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
        """Save both GNN weights."""
        torch.save(self.gnn_z.state_dict(), path_z)
        torch.save(self.gnn_x.state_dict(), path_x)
        print(f"  Saved GNN-Z → {path_z}")
        print(f"  Saved GNN-X → {path_x}")

    def load(self, path_z: str, path_x: str) -> None:
        """Load both GNN weights."""
        self.gnn_z.load_state_dict(torch.load(path_z, map_location=self.device))
        self.gnn_x.load_state_dict(torch.load(path_x, map_location=self.device))
        print(f"  Loaded GNN-Z ← {path_z}")
        print(f"  Loaded GNN-X ← {path_x}")
