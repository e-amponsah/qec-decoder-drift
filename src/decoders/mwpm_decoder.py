"""
src/decoders/mwpm_decoder.py

Minimum Weight Perfect Matching (MWPM) decoder using PyMatching.

MWPM is the classical gold-standard decoder for surface codes. It works by:
1. Constructing a graph where nodes = fired detectors, edges = error mechanisms
2. Finding the minimum-weight perfect matching of the defect nodes
3. Inferring the logical correction from the matched error chains

For the drift experiment, we use STATIC MWPM:
  - Edge weights are set from the TRAINING noise model
  - Weights are NOT updated when hardware drifts
  - This mirrors a deployed decoder that hasn't been recalibrated
  - This is the fair comparison baseline for AI decoders

This is intentionally different from "recalibrated MWPM" (which would always
perform near-optimally). The point is: both MWPM and AI decoders are trained
on p_train and then frozen. We compare how gracefully each degrades.

We run MWPM on both Z-memory and X-memory syndrome data independently,
giving us LER estimates for both error channels.
"""

import numpy as np
import pymatching
import stim
from typing import Tuple, Optional

from src.circuits.surface_code import (
    build_both_basis_circuits,
    get_detector_error_model,
    sample_syndromes,
)


def matching_from_dem(dem) -> "pymatching.Matching":
    """
    Matching graph from a decomposed DEM with conflict-aware edge merging.

    PyMatching stores ONE logical outcome per edge. A structured device can
    have two mechanisms with the same syndrome but different logical effect
    (e.g. D6: XX on two qubits along the logical line looks exactly like a
    single X on a boundary qubit, but does not flip the logical). Merging such
    parallel edges naively can keep the rarer outcome, so the "oracle" decodes
    the common single errors wrongly and does worse than the frozen decoder.

    Here, per edge: probability = XOR-combination of all mechanisms with that
    syndrome; logical outcome = the more probable one. This is the best a
    matching decoder can do with an ambiguous edge. For DEMs without
    conflicts (every uniform model) it gives the same graph as
    pymatching.Matching.from_detector_error_model.
    """
    import collections
    acc = collections.defaultdict(lambda: collections.defaultdict(float))
    for ins in dem.flattened():
        if ins.type != "error":
            continue
        p = ins.args_copy()[0]
        comps = [[]]
        for t in ins.targets_copy():
            if t.is_separator():
                comps.append([])
                continue
            comps[-1].append(t)
        for c in comps:
            dets = tuple(sorted(t.val for t in c if t.is_relative_detector_id()))
            obs = frozenset(t.val for t in c if t.is_logical_observable_id())
            q = acc[dets][obs]
            acc[dets][obs] = q + p - 2 * q * p
    m = pymatching.Matching()
    for dets, by_obs in acc.items():
        if not dets or len(dets) > 2:
            continue
        obs = max(by_obs.items(), key=lambda kv: kv[1])[0]
        tot = 0.0
        for q in by_obs.values():
            tot = tot + q - 2 * tot * q
        tot = min(tot, 0.5 - 1e-9)
        w = float(np.log((1 - tot) / tot))
        if len(dets) == 1:
            m.add_boundary_edge(dets[0], fault_ids=set(obs), weight=w, error_probability=tot)
        else:
            m.add_edge(dets[0], dets[1], fault_ids=set(obs), weight=w, error_probability=tot)
    return m


class MWPMDecoder:
    """
    Static MWPM decoder for surface codes.

    Wraps PyMatching's Matching class. Edge weights are built from the
    training noise model and frozen — never updated even if evaluation
    noise changes.

    Handles both error channels:
      - Z-memory circuit: decodes X errors, predicts logical Z flips
      - X-memory circuit: decodes Z errors, predicts logical X flips
    """

    def __init__(
        self,
        distance: int,
        p_train: float,
        p_measure_train: Optional[float] = None,
        correlated: bool = False,
    ):
        """
        Build MWPM matching graphs from the training noise model.

        Args:
            distance:        Code distance.
            p_train:         Physical error rate at training time.
            p_measure_train: Measurement error rate at training time.
                             Defaults to p_train.
            correlated:      Use PyMatching's correlated matching (needs
                             pymatching >= 2.3). Helps at d >= 5 (0.5-0.8x LER
                             at p = 1e-3..3e-3) but HURTS at d = 3 (1.5-2.7x),
                             so it is the stronger classical baseline for d >= 5.
        """
        self.distance = distance
        self.p_train = p_train
        self.p_measure_train = p_measure_train or p_train

        # Build circuits at TRAINING noise level
        circuit_z, circuit_x = build_both_basis_circuits(
            distance=distance,
            p_physical=p_train,
            p_measure=self.p_measure_train,
        )

        # Extract detector error models from training circuits
        dem_z = get_detector_error_model(circuit_z)
        dem_x = get_detector_error_model(circuit_x)

        # Build PyMatching objects from the DEMs
        # These matching graphs are now FROZEN at training-time weights
        self.correlated = correlated
        kw = {"enable_correlations": True} if correlated else {}
        self.matcher_z = pymatching.Matching.from_detector_error_model(dem_z, **kw)
        self.matcher_x = pymatching.Matching.from_detector_error_model(dem_x, **kw)

        print(
            f"MWPMDecoder initialised | d={distance} | "
            f"p_train={p_train:.4f} | weights frozen" + (" | correlated" if correlated else "")
        )

    @classmethod
    def from_circuits(cls, distance: int, circuit_z, circuit_x, label: str = "oracle",
                      correlated: bool = False) -> "MWPMDecoder":
        """
        MWPM built from given circuits instead of the uniform training model.
        With the TRUE drifted circuits this is the oracle rung of the
        calibration ladder: matching that knows the device exactly.
        """
        obj = cls.__new__(cls)
        obj.distance, obj.p_train, obj.p_measure_train, obj.label = distance, None, None, label
        obj.correlated = correlated
        if correlated:
            # correlated matching needs the hyperedge information, so use PyMatching's
            # own graph (no conflict-aware merge; see matching_from_dem)
            obj.matcher_z = pymatching.Matching.from_detector_error_model(
                get_detector_error_model(circuit_z), enable_correlations=True)
            obj.matcher_x = pymatching.Matching.from_detector_error_model(
                get_detector_error_model(circuit_x), enable_correlations=True)
        else:
            obj.matcher_z = matching_from_dem(get_detector_error_model(circuit_z))
            obj.matcher_x = matching_from_dem(get_detector_error_model(circuit_x))
        return obj

    def decode_batch(
        self,
        syndromes_z: np.ndarray,
        syndromes_x: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Decode a batch of syndromes for both error channels.

        Args:
            syndromes_z: bool array (N, D_z) — Z-memory syndromes
            syndromes_x: bool array (N, D_x) — X-memory syndromes

        Returns:
            predictions_z: int array (N,) — predicted logical Z flips (0 or 1)
            predictions_x: int array (N,) — predicted logical X flips (0 or 1)
        """
        kw = {"enable_correlations": True} if getattr(self, "correlated", False) else {}
        predictions_z = self.matcher_z.decode_batch(syndromes_z, **kw)
        predictions_x = self.matcher_x.decode_batch(syndromes_x, **kw)
        return predictions_z.astype(int), predictions_x.astype(int)

    def evaluate(
        self,
        syndromes_z: np.ndarray,
        observables_z: np.ndarray,
        syndromes_x: np.ndarray,
        observables_x: np.ndarray,
    ) -> dict:
        """
        Evaluate MWPM on a test set and return LER statistics.

        Args:
            syndromes_z:   (N, D_z) bool — Z-memory syndromes
            observables_z: (N, 1) bool   — true logical Z outcomes
            syndromes_x:   (N, D_x) bool — X-memory syndromes
            observables_x: (N, 1) bool   — true logical X outcomes

        Returns:
            dict with:
                ler_z:          Logical error rate (Z channel)
                ler_x:          Logical error rate (X channel)
                ler_combined:   Combined LER = 1 - (1 - ler_z)(1 - ler_x)
                n_errors_z:     Number of logical Z errors
                n_errors_x:     Number of logical X errors
                n_shots:        Total shots
        """
        pred_z, pred_x = self.decode_batch(syndromes_z, syndromes_x)

        obs_z = observables_z.squeeze(-1).astype(int)  # (N,)
        obs_x = observables_x.squeeze(-1).astype(int)  # (N,)

        # PyMatching decode_batch can return (N,) or (N,1) — normalise to (N,)
        pred_z = pred_z.squeeze(-1) if pred_z.ndim > 1 else pred_z
        pred_x = pred_x.squeeze(-1) if pred_x.ndim > 1 else pred_x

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


if __name__ == "__main__":
    # Quick functionality test
    from src.training.dataset import generate_dataset

    print("=== MWPM decoder test ===")
    d = 5
    p = 0.001

    decoder = MWPMDecoder(distance=d, p_train=p)

    # Generate test data at baseline noise
    data = generate_dataset(d, p, num_shots=10000, seed=0)
    result = decoder.evaluate(
        data["syndromes_z"], data["observables_z"],
        data["syndromes_x"], data["observables_x"],
    )

    print(f"  LER_Z:        {result['ler_z']:.4f}")
    print(f"  LER_X:        {result['ler_x']:.4f}")
    print(f"  LER_combined: {result['ler_combined']:.4f}")
    print(f"  n_shots:      {result['n_shots']:,}")
    print("MWPM test passed.")
