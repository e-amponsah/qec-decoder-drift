"""
tests/test_gnn_batching.py

The vectorised make_graph_batch() must build exactly the same batch as the
original dem_to_graph() + Batch.from_data_list(), and give the same model
output, at every code distance.
"""
import os
import sys

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.dataset import generate_dataset
from src.decoders.gnn_decoder import DualChannelGNNDecoder, dem_to_graph, make_graph_batch


@pytest.mark.parametrize("distance", [3, 5])
def test_batch_tensors_identical(distance):
    dec = DualChannelGNNDecoder(distance=distance, p_train=0.002, hidden_dim=16, num_layers=2, heads=1, device="cpu")
    data = generate_dataset(distance, 0.002, num_shots=17, seed=5)
    for gt, syn in ((dec._graph_tensors_z, data["syndromes_z"]), (dec._graph_tensors_x, data["syndromes_x"])):
        old = Batch.from_data_list(dem_to_graph(gt, syn))
        new = make_graph_batch(gt, syn)
        assert torch.equal(old.x, new.x)
        assert torch.equal(old.edge_index, new.edge_index)
        assert torch.equal(old.edge_attr, new.edge_attr)
        assert torch.equal(old.batch, new.batch)
        assert new.num_graphs == 17


def test_model_output_identical():
    torch.manual_seed(0)
    dec = DualChannelGNNDecoder(distance=3, p_train=0.001, hidden_dim=32, num_layers=3, heads=2, device="cpu")
    data = generate_dataset(3, 0.003, num_shots=40, seed=9)
    model, gt, syn = dec.gnn_z.eval(), dec._graph_tensors_z, data["syndromes_z"]
    with torch.no_grad():
        a = model(Batch.from_data_list(dem_to_graph(gt, syn)))
        b = model(make_graph_batch(gt, syn))
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_accepts_tensor_input():
    dec = DualChannelGNNDecoder(distance=3, p_train=0.001, hidden_dim=16, num_layers=2, heads=1, device="cpu")
    data = generate_dataset(3, 0.001, num_shots=8, seed=1)
    a = make_graph_batch(dec._graph_tensors_z, data["syndromes_z"])
    b = make_graph_batch(dec._graph_tensors_z, torch.from_numpy(data["syndromes_z"].astype(np.float32)))
    assert torch.equal(a.x, b.x)


def test_predict_unchanged_end_to_end():
    torch.manual_seed(1)
    dec = DualChannelGNNDecoder(distance=3, p_train=0.001, hidden_dim=16, num_layers=2, heads=1, device="cpu")
    data = generate_dataset(3, 0.002, num_shots=50, seed=2)
    lz, lx = dec.predict_logits_batch(data["syndromes_z"], data["syndromes_x"], batch_size=16)
    with torch.no_grad():
        ref = dec.gnn_z.eval()(Batch.from_data_list(dem_to_graph(dec._graph_tensors_z, data["syndromes_z"]))).squeeze(1).numpy()
    np.testing.assert_allclose(lz, ref, rtol=1e-5, atol=1e-6)
