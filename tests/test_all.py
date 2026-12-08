"""
tests/test_circuits.py — Circuit generation and data sampling tests
tests/test_decoders.py — Decoder correctness tests  
tests/test_ler_estimator.py — Statistical estimation tests

Run all with:  python -m pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pytest
import torch

# ═══════════════════════════════════════════════════════════════════
# test_circuits.py
# ═══════════════════════════════════════════════════════════════════

from src.circuits.surface_code import (
    build_surface_code_circuit,
    build_both_basis_circuits,
    sample_syndromes,
    get_circuit_info,
)


class TestCircuits:

    @pytest.mark.parametrize("distance", [3, 5, 7])
    def test_circuit_qubit_count(self, distance):
        circuit = build_surface_code_circuit(distance, p_physical=0.001)
        # Rotated surface code: d^2 data + (d^2 - 1) measure qubits. Stim's
        # num_qubits is the highest (sparse, coordinate-based) index + 1, so
        # count the qubits that actually have coordinates instead.
        used = len(circuit.get_final_qubit_coordinates())
        assert used == 2 * distance ** 2 - 1, \
            f"Expected {2 * distance ** 2 - 1} qubits, got {used}"

    @pytest.mark.parametrize("distance", [3, 5, 7])
    def test_both_basis_circuits(self, distance):
        cz, cx = build_both_basis_circuits(distance, p_physical=0.001)
        info_z = get_circuit_info(cz)
        info_x = get_circuit_info(cx)
        # Both circuits should encode 1 logical observable
        assert info_z["num_observables"] == 1
        assert info_x["num_observables"] == 1
        # Both circuits should use the same number of qubits as each other
        assert info_z["num_qubits"] == info_x["num_qubits"]
        # Stim's num_qubits includes internal ancilla and can exceed d^2
        assert info_z["num_qubits"] >= distance ** 2

    @pytest.mark.parametrize("distance", [3, 5])
    def test_syndrome_sampling_shapes(self, distance):
        circuit = build_surface_code_circuit(distance, p_physical=0.001)
        n_shots = 100
        syndromes, observables = sample_syndromes(circuit, n_shots, seed=0)
        info = get_circuit_info(circuit)
        assert syndromes.shape == (n_shots, info["num_detectors"])
        assert observables.shape == (n_shots, 1)
        assert syndromes.dtype == bool
        assert observables.dtype == bool

    def test_syndrome_reproducibility(self):
        """Same seed → same data."""
        circuit = build_surface_code_circuit(3, p_physical=0.001)
        s1, o1 = sample_syndromes(circuit, 50, seed=42)
        s2, o2 = sample_syndromes(circuit, 50, seed=42)
        np.testing.assert_array_equal(s1, s2)
        np.testing.assert_array_equal(o1, o2)

    def test_syndrome_seed_independence(self):
        """Different seeds → different data (with overwhelming probability)."""
        circuit = build_surface_code_circuit(5, p_physical=0.001)
        s1, _ = sample_syndromes(circuit, 500, seed=1)
        s2, _ = sample_syndromes(circuit, 500, seed=2)
        assert not np.array_equal(s1, s2)

    def test_zero_noise_no_detectors(self):
        """At p=0 (no noise), no detectors should fire."""
        circuit = build_surface_code_circuit(3, p_physical=0.0)
        syndromes, observables = sample_syndromes(circuit, 100, seed=0)
        assert syndromes.sum() == 0, "No detectors should fire at zero noise"
        assert observables.sum() == 0, "No logical errors at zero noise"

    @pytest.mark.parametrize("p", [0.0005, 0.001, 0.005])
    def test_detection_rate_increases_with_noise(self, p):
        """Higher noise → more detectors fire on average."""
        circuit_lo = build_surface_code_circuit(5, p_physical=0.0005)
        circuit_hi = build_surface_code_circuit(5, p_physical=0.005)
        s_lo, _ = sample_syndromes(circuit_lo, 1000, seed=0)
        s_hi, _ = sample_syndromes(circuit_hi, 1000, seed=0)
        assert s_hi.mean() > s_lo.mean(), \
            "Higher noise should produce more detector firings"


# ═══════════════════════════════════════════════════════════════════
# test_decoders.py
# ═══════════════════════════════════════════════════════════════════

from src.training.dataset import generate_dataset, SyndromeDataset
from src.decoders.mwpm_decoder import MWPMDecoder
from src.decoders.gnn_decoder import DualChannelGNNDecoder
from src.decoders.transformer_decoder import DualChannelTransformerDecoder


class TestMWPMDecoder:

    def test_mwpm_initialises(self):
        decoder = MWPMDecoder(distance=3, p_train=0.001)
        assert decoder.distance == 3
        assert decoder.p_train == 0.001

    def test_mwpm_evaluate_returns_correct_keys(self):
        decoder = MWPMDecoder(distance=3, p_train=0.001)
        data = generate_dataset(3, 0.001, num_shots=200, seed=0)
        result = decoder.evaluate(
            data["syndromes_z"], data["observables_z"],
            data["syndromes_x"], data["observables_x"],
        )
        for key in ["ler_z", "ler_x", "ler_combined", "n_errors_z", "n_errors_x", "n_shots"]:
            assert key in result, f"Missing key: {key}"

    def test_mwpm_ler_in_valid_range(self):
        decoder = MWPMDecoder(distance=5, p_train=0.001)
        data = generate_dataset(5, 0.001, num_shots=500, seed=1)
        result = decoder.evaluate(
            data["syndromes_z"], data["observables_z"],
            data["syndromes_x"], data["observables_x"],
        )
        assert 0.0 <= result["ler_z"] <= 1.0
        assert 0.0 <= result["ler_x"] <= 1.0
        assert 0.0 <= result["ler_combined"] <= 1.0

    def test_mwpm_combined_ler_formula(self):
        """ler_combined = 1 - (1-ler_z)(1-ler_x)"""
        decoder = MWPMDecoder(distance=3, p_train=0.001)
        data = generate_dataset(3, 0.001, num_shots=300, seed=2)
        result = decoder.evaluate(
            data["syndromes_z"], data["observables_z"],
            data["syndromes_x"], data["observables_x"],
        )
        expected = 1.0 - (1.0 - result["ler_z"]) * (1.0 - result["ler_x"])
        assert abs(result["ler_combined"] - expected) < 1e-10

    def test_mwpm_low_ler_below_threshold(self):
        """MWPM should achieve LER << 0.5 at p=0.001 (well below threshold)."""
        decoder = MWPMDecoder(distance=5, p_train=0.001)
        data = generate_dataset(5, 0.001, num_shots=2000, seed=3)
        result = decoder.evaluate(
            data["syndromes_z"], data["observables_z"],
            data["syndromes_x"], data["observables_x"],
        )
        assert result["ler_combined"] < 0.1, \
            f"MWPM LER too high at p=0.001: {result['ler_combined']:.4f}"


class TestGNNDecoder:

    def test_gnn_initialises(self):
        decoder = DualChannelGNNDecoder(distance=3, p_train=0.001, device="cpu")
        assert decoder.distance == 3

    def test_gnn_predict_batch_shapes(self):
        decoder = DualChannelGNNDecoder(distance=3, p_train=0.001, device="cpu")
        data = generate_dataset(3, 0.001, num_shots=50, seed=0)
        pred_z, pred_x = decoder.predict_batch(
            data["syndromes_z"], data["syndromes_x"], batch_size=16
        )
        assert pred_z.shape == (50,)
        assert pred_x.shape == (50,)
        assert set(np.unique(pred_z)).issubset({0, 1})
        assert set(np.unique(pred_x)).issubset({0, 1})

    def test_gnn_evaluate_returns_valid_ler(self):
        decoder = DualChannelGNNDecoder(distance=3, p_train=0.001, device="cpu")
        data = generate_dataset(3, 0.001, num_shots=100, seed=0)
        result = decoder.evaluate(
            data["syndromes_z"], data["observables_z"],
            data["syndromes_x"], data["observables_x"],
        )
        assert 0.0 <= result["ler_combined"] <= 1.0


class TestTransformerDecoder:

    def test_transformer_initialises(self):
        decoder = DualChannelTransformerDecoder(distance=3, p_train=0.001, device="cpu")
        assert decoder.distance == 3
        assert decoder.num_detectors_z > 0

    def test_transformer_forward_shape(self):
        decoder = DualChannelTransformerDecoder(
            distance=3, p_train=0.001, embed_dim=32, num_heads=2,
            num_layers=2, ffn_dim=64, device="cpu"
        )
        data = generate_dataset(3, 0.001, num_shots=20, seed=0)
        pred_z, pred_x = decoder.predict_batch(
            data["syndromes_z"], data["syndromes_x"], batch_size=10
        )
        assert pred_z.shape == (20,)
        assert pred_x.shape == (20,)

    def test_transformer_evaluate_valid_range(self):
        decoder = DualChannelTransformerDecoder(
            distance=3, p_train=0.001, embed_dim=32, num_heads=2,
            num_layers=2, ffn_dim=64, device="cpu"
        )
        data = generate_dataset(3, 0.001, num_shots=100, seed=0)
        result = decoder.evaluate(
            data["syndromes_z"], data["observables_z"],
            data["syndromes_x"], data["observables_x"],
        )
        assert 0.0 <= result["ler_combined"] <= 1.0


# ═══════════════════════════════════════════════════════════════════
# test_ler_estimator.py
# ═══════════════════════════════════════════════════════════════════

from src.evaluation.ler_estimator import (
    wilson_confidence_interval,
    estimate_ler,
    estimate_combined_ler,
    shots_needed_for_target_precision,
)


class TestLEREstimator:

    def test_wilson_ci_contains_true_proportion(self):
        """Wilson CI should contain the true proportion for simple cases."""
        lo, hi = wilson_confidence_interval(n_errors=100, n_shots=1000)
        assert lo <= 0.1 <= hi

    def test_wilson_ci_zero_errors(self):
        """At zero errors, CI lower should be 0 (within floating point tolerance)."""
        lo, hi = wilson_confidence_interval(n_errors=0, n_shots=1000)
        assert lo == pytest.approx(0.0, abs=1e-9)
        assert hi > 0.0

    def test_wilson_ci_all_errors(self):
        """At all errors, CI upper should be 1."""
        lo, hi = wilson_confidence_interval(n_errors=1000, n_shots=1000)
        assert lo < 1.0
        assert hi == 1.0

    def test_wilson_ci_bounds_valid(self):
        """CI bounds must be in [0, 1] and ordered."""
        for n_err in [0, 1, 10, 100, 999, 1000]:
            lo, hi = wilson_confidence_interval(n_err, 1000)
            assert 0.0 <= lo <= hi <= 1.0

    def test_estimate_ler_reliable_flag(self):
        """reliable=True only when n_errors >= 100."""
        r_unreliable = estimate_ler(n_errors=50,  n_shots=10000)
        r_reliable   = estimate_ler(n_errors=100, n_shots=10000)
        assert not r_unreliable["reliable"]
        assert r_reliable["reliable"]

    def test_combined_ler_formula(self):
        """LER_combined = 1 - (1 - LER_Z)(1 - LER_X)"""
        result = estimate_combined_ler(n_errors_z=100, n_errors_x=80, n_shots=10000)
        expected = 1.0 - (1.0 - result["ler_z"]) * (1.0 - result["ler_x"])
        assert abs(result["ler_combined"] - expected) < 1e-10

    def test_combined_ler_ci_ordered(self):
        """CI lower < point estimate < CI upper for combined LER."""
        result = estimate_combined_ler(n_errors_z=200, n_errors_x=180, n_shots=10000)
        assert result["ci_lower_combined"] <= result["ler_combined"] <= result["ci_upper_combined"]

    def test_shots_needed_reasonable(self):
        """Shots needed should scale inversely with LER."""
        n_high_ler = shots_needed_for_target_precision(expected_ler=0.01)
        n_low_ler  = shots_needed_for_target_precision(expected_ler=0.001)
        assert n_low_ler > n_high_ler, "Lower LER should require more shots"

    def test_dataset_summary_both_channels(self):
        """SyndromeDataset should correctly count logical errors in both channels."""
        from src.training.dataset import generate_dataset, SyndromeDataset
        data = generate_dataset(3, 0.005, num_shots=5000, seed=0)
        ds = SyndromeDataset(data)
        summary = ds.summary()
        assert "logical_Z_flips" in summary
        assert "logical_X_flips" in summary


if __name__ == "__main__":
    # Run tests without pytest
    import traceback

    test_classes = [
        TestCircuits, TestMWPMDecoder, TestGNNDecoder,
        TestTransformerDecoder, TestLEREstimator,
    ]
    passed = failed = 0

    for cls in test_classes:
        instance = cls()
        for name in dir(instance):
            if not name.startswith("test_"):
                continue
            method = getattr(instance, name)
            try:
                # Handle parametrized tests
                if hasattr(method, "pytestmark"):
                    method()
                else:
                    method()
                print(f"  ✓ {cls.__name__}.{name}")
                passed += 1
            except Exception as e:
                print(f"  ✗ {cls.__name__}.{name}: {e}")
                traceback.print_exc()
                failed += 1

    print(f"\n{passed} passed, {failed} failed")
