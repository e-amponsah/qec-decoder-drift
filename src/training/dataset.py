"""
src/training/dataset.py

Syndrome dataset generation and PyTorch Dataset classes.

Handles:
  - Generating raw syndrome + label data from Stim
  - Saving/loading datasets to disk
  - PyTorch Dataset wrappers for the GNN and Transformer training loops
  - Both Z-memory and X-memory circuits (both error channels)

Data format on disk (NPZ):
  syndromes_z:   (N, num_detectors_z) bool — Z-memory syndrome bits
  observables_z: (N, 1) bool             — Z-memory logical observable
  syndromes_x:   (N, num_detectors_x) bool — X-memory syndrome bits
  observables_x: (N, 1) bool             — X-memory logical observable
  p_physical:    scalar float            — noise level used to generate this data
  distance:      scalar int              — code distance
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional
import stim

from src.circuits.surface_code import build_both_basis_circuits, sample_syndromes, get_circuit_info


# ─── Data Generation ──────────────────────────────────────────────────────────

def generate_dataset(
    distance: int,
    p_physical: float,
    num_shots: int,
    seed: int = 42,
    p_measure: Optional[float] = None,
) -> dict:
    """
    Generate a complete syndrome dataset for both error channels.

    Both Z-memory (tracks X-error channel → logical Z flips) and
    X-memory (tracks Z-error channel → logical X flips) circuits are
    sampled independently. This gives us full coverage of both error types.

    Args:
        distance:    Code distance.
        p_physical:  Physical error rate (gate + idle noise).
        num_shots:   Number of Monte Carlo syndrome samples.
        seed:        RNG seed for reproducibility.
        p_measure:   Measurement error rate. Defaults to p_physical.

    Returns:
        Dictionary containing:
            syndromes_z, observables_z: Z-memory data (X-error channel)
            syndromes_x, observables_x: X-memory data (Z-error channel)
            p_physical, distance, num_shots: metadata
    """
    if p_measure is None:
        p_measure = p_physical

    circuit_z, circuit_x = build_both_basis_circuits(
        distance=distance,
        p_physical=p_physical,
        p_measure=p_measure,
    )

    # Sample Z-memory (detects X errors → logical Z flips)
    syndromes_z, observables_z = sample_syndromes(circuit_z, num_shots, seed=seed)

    # Sample X-memory (detects Z errors → logical X flips)
    # Use seed+1 so the two channels are independent samples
    syndromes_x, observables_x = sample_syndromes(circuit_x, num_shots, seed=seed + 1)

    return {
        "syndromes_z": syndromes_z,           # (N, num_detectors) bool
        "observables_z": observables_z,        # (N, 1) bool
        "syndromes_x": syndromes_x,            # (N, num_detectors) bool
        "observables_x": observables_x,        # (N, 1) bool
        "p_physical": p_physical,
        "distance": distance,
        "num_shots": num_shots,
        "num_detectors_z": syndromes_z.shape[1],
        "num_detectors_x": syndromes_x.shape[1],
    }


def generate_dataset_from_spec(distance: int, spec, num_shots: int, seed: int = 42,
                               rounds: Optional[int] = None) -> dict:
    """
    Same output as generate_dataset(), but for a structured (drifted) device
    described by a NoiseSpec from src/circuits/noise_model.py.
    The decoders see the same detector layout, so every trained decoder can be
    evaluated on these shots unchanged.
    """
    from src.circuits.noise_model import build_both_bases
    circuit_z, circuit_x = build_both_bases(distance, spec, rounds)
    syndromes_z, observables_z = sample_syndromes(circuit_z, num_shots, seed=seed)
    syndromes_x, observables_x = sample_syndromes(circuit_x, num_shots, seed=seed + 1)
    return {
        "syndromes_z": syndromes_z, "observables_z": observables_z,
        "syndromes_x": syndromes_x, "observables_x": observables_x,
        "p_physical": spec.p, "distance": distance, "num_shots": num_shots,
        "num_detectors_z": syndromes_z.shape[1], "num_detectors_x": syndromes_x.shape[1],
        "drift_label": spec.label,
    }


def save_dataset(dataset: dict, path: str) -> None:
    """Save dataset to compressed NPZ file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        syndromes_z=dataset["syndromes_z"],
        observables_z=dataset["observables_z"],
        syndromes_x=dataset["syndromes_x"],
        observables_x=dataset["observables_x"],
        p_physical=np.array(dataset["p_physical"]),
        distance=np.array(dataset["distance"]),
        num_shots=np.array(dataset["num_shots"]),
    )
    print(f"  Saved {dataset['num_shots']:,} shots → {path}")


def load_dataset(path: str) -> dict:
    """Load dataset from NPZ file."""
    data = np.load(path)
    return {
        "syndromes_z": data["syndromes_z"],
        "observables_z": data["observables_z"],
        "syndromes_x": data["syndromes_x"],
        "observables_x": data["observables_x"],
        "p_physical": float(data["p_physical"]),
        "distance": int(data["distance"]),
        "num_shots": int(data["num_shots"]),
        "num_detectors_z": data["syndromes_z"].shape[1],
        "num_detectors_x": data["syndromes_x"].shape[1],
    }


# ─── PyTorch Datasets ─────────────────────────────────────────────────────────

class SyndromeDataset(Dataset):
    """
    PyTorch Dataset for syndrome → logical label classification.

    Used for GNN and Transformer training.

    Each item: (syndrome_vector, label)
      syndrome_vector: float32 tensor of shape (num_detectors,)
                       1.0 = detector fired, 0.0 = detector silent
      label:           float32 tensor of shape (2,)
                       label[0] = logical Z flip (from Z-memory circuit)
                       label[1] = logical X flip (from X-memory circuit)

    We train a single model that predicts both simultaneously using a
    two-output head. The combined logical error rate is derived from both.
    """

    def __init__(self, dataset: dict):
        """
        Args:
            dataset: Output of generate_dataset() or load_dataset().
        """
        self.syndromes_z = torch.tensor(
            dataset["syndromes_z"].astype(np.float32)
        )  # (N, D_z)
        self.observables_z = torch.tensor(
            dataset["observables_z"].astype(np.float32)
        )  # (N, 1)

        self.syndromes_x = torch.tensor(
            dataset["syndromes_x"].astype(np.float32)
        )  # (N, D_x)
        self.observables_x = torch.tensor(
            dataset["observables_x"].astype(np.float32)
        )  # (N, 1)

        self.p_physical = dataset["p_physical"]
        self.distance = dataset["distance"]
        self.num_detectors_z = dataset["num_detectors_z"]
        self.num_detectors_x = dataset["num_detectors_x"]

        assert len(self.syndromes_z) == len(self.syndromes_x), \
            "Z and X datasets must have same number of shots"

    def __len__(self) -> int:
        return len(self.syndromes_z)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            syndrome_z:   float32 (D_z,) — Z-memory syndrome (X-error channel)
            label_z:      float32 (1,)   — logical Z flip label
            syndrome_x:   float32 (D_x,) — X-memory syndrome (Z-error channel)
            label_x:      float32 (1,)   — logical X flip label
        """
        return (
            self.syndromes_z[idx],
            self.observables_z[idx],
            self.syndromes_x[idx],
            self.observables_x[idx],
        )

    def summary(self) -> str:
        n = len(self)
        lz = self.observables_z.sum().item()
        lx = self.observables_x.sum().item()
        return (
            f"SyndromeDataset | d={self.distance} | p={self.p_physical:.4f} | "
            f"N={n:,} | "
            f"logical_Z_flips={lz:,} ({100*lz/n:.2f}%) | "
            f"logical_X_flips={lx:,} ({100*lx/n:.2f}%)"
        )


def make_dataloader(
    dataset: SyndromeDataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader from a SyndromeDataset."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


# ─── Dataset Generation Pipeline ──────────────────────────────────────────────

def generate_and_save_splits(
    distance: int,
    p_train: float,
    n_train: int,
    n_val: int,
    data_dir: str,
    seed: int = 42,
) -> Tuple[str, str]:
    """
    Generate and save train + validation splits at the training noise level.

    Args:
        distance:  Code distance.
        p_train:   Training (baseline) physical error rate.
        n_train:   Number of training shots.
        n_val:     Number of validation shots.
        data_dir:  Root data directory.
        seed:      Base random seed.

    Returns:
        (train_path, val_path) — paths to saved NPZ files.
    """
    base = os.path.join(data_dir, "raw", f"d{distance}_p{p_train:.4f}")

    train_path = base + "_train.npz"
    val_path = base + "_val.npz"

    print(f"\nGenerating training data: d={distance}, p={p_train:.4f}")
    train_data = generate_dataset(distance, p_train, n_train, seed=seed)
    save_dataset(train_data, train_path)
    ds = SyndromeDataset(train_data)
    print(f"  {ds.summary()}")

    print(f"Generating validation data: d={distance}, p={p_train:.4f}")
    val_data = generate_dataset(distance, p_train, n_val, seed=seed + 10000)
    save_dataset(val_data, val_path)
    ds = SyndromeDataset(val_data)
    print(f"  {ds.summary()}")

    return train_path, val_path


def generate_test_splits(
    distance: int,
    p_eval_values: list,
    n_test: int,
    data_dir: str,
    seed: int = 99,
    force: bool = False,
) -> dict:
    """
    Generate test sets at each drift level in p_eval_values.

    An existing file is reused only if it holds exactly n_test shots;
    otherwise (or with force=True) it is regenerated. This stops undersized
    dry-run test sets from silently surviving into a full run.

    These are generated AFTER training. Decoders are evaluated on each
    with weights frozen from training.

    Returns:
        dict mapping p_eval → path to saved NPZ file
    """
    paths = {}
    print(f"\nGenerating test sets: d={distance}, {len(p_eval_values)} drift levels")
    for i, p_eval in enumerate(p_eval_values):
        path = os.path.join(
            data_dir, "raw", f"d{distance}_p{p_eval:.4f}_test.npz"
        )
        if os.path.exists(path) and not force:
            with np.load(path) as existing:
                n_existing = int(existing["num_shots"])
            if n_existing == n_test:
                print(f"  [skip] d={distance}, p_eval={p_eval:.4f} already exists ({n_existing:,} shots)")
                paths[p_eval] = path
                continue
            print(f"  [regen] d={distance}, p_eval={p_eval:.4f}: file has {n_existing:,} shots, need {n_test:,}")
        data = generate_dataset(distance, p_eval, n_test, seed=seed + i * 1000)
        save_dataset(data, path)
        ds = SyndromeDataset(data)
        print(f"  {ds.summary()}")
        paths[p_eval] = path

    return paths


if __name__ == "__main__":
    # Quick smoke test — generate a tiny dataset and verify shapes
    print("=== Dataset smoke test ===")
    data = generate_dataset(distance=3, p_physical=0.001, num_shots=1000)
    ds = SyndromeDataset(data)
    print(ds.summary())
    sz, lz, sx, lx = ds[0]
    print(f"syndrome_z shape: {sz.shape}, label_z: {lz.item():.0f}")
    print(f"syndrome_x shape: {sx.shape}, label_x: {lx.item():.0f}")
    print("Smoke test passed.")
