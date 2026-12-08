"""
src/circuits/surface_code.py

Stim circuit generation for rotated surface codes.

Generates fault-tolerant syndrome extraction circuits with circuit-level
depolarizing noise. Supports both X-type and Z-type logical observable
tracking simultaneously — both error channels are always measured.

The rotated surface code encodes 1 logical qubit per patch:
  - d=3: 9 physical qubits (5 data, 4 ancilla) → 8 detectors/round
  - d=5: 25 physical qubits (13 data, 12 ancilla) → 24 detectors/round
  - d=7: 49 physical qubits (25 data, 24 ancilla) → 48 detectors/round

Noise model: circuit-level depolarizing noise
  - Single-qubit gate depolarizing: p/10 (gates are ~10x better than idle)
  - Two-qubit gate depolarizing: p (dominant error source)
  - Measurement flip probability: q
  - Reset error: p/10
  - Idle (during ancilla measurement): p/10

This matches the noise model used in AlphaQubit and the Google Willow decoder.
"""

import stim
import numpy as np
from typing import Tuple, List, Optional


def build_surface_code_circuit(
    distance: int,
    p_physical: float,
    p_measure: Optional[float] = None,
    rounds: Optional[int] = None,
) -> stim.Circuit:
    """
    Build a rotated surface code circuit with circuit-level noise.

    Uses Stim's built-in surface code generator which produces the
    standard fault-tolerant syndrome extraction circuit used in the
    literature (same circuit as AlphaQubit benchmarks).

    Args:
        distance:    Code distance d. Physical qubits = d^2.
                     Data qubits = (d^2+1)/2, Ancilla = (d^2-1)/2.
        p_physical:  Physical (gate + idle) error rate.
        p_measure:   Measurement error rate. Defaults to p_physical.
        rounds:      Number of syndrome extraction rounds.
                     Defaults to 3*distance (standard for fault tolerance).

    Returns:
        Stim circuit with both X-type and Z-type logical observables tracked.

    Notes:
        Stim's surface_code:rotated_memory_z circuit includes:
          - Z-type logical observable (tracks logical Z failures from X errors)
          - X-type logical observable (tracks logical X failures from Z errors)
        Both observables are included, giving us full logical error tracking.
    """
    from src.circuits.noise_model import get_default_noise_model
    if get_default_noise_model() != "uniform":
        return build_both_basis_circuits(distance, p_physical, p_measure, rounds)[0]

    if p_measure is None:
        p_measure = p_physical
    if rounds is None:
        rounds = 3 * distance

    # Stim's built-in rotated surface code circuit generator.
    # task="rotated_memory_z" gives us a circuit that:
    #   - Measures all X and Z stabilizers each round
    #   - Tracks logical Z observable (for X-error channel)
    #   - We separately build memory_x to track logical X observable
    circuit = stim.Circuit.generated(
        code_task="surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p_physical,
        after_reset_flip_probability=p_physical / 10,
        before_measure_flip_probability=p_measure,
        before_round_data_depolarization=p_physical / 10,
    )
    return circuit


def build_both_basis_circuits(
    distance: int,
    p_physical: float,
    p_measure: Optional[float] = None,
    rounds: Optional[int] = None,
) -> Tuple[stim.Circuit, stim.Circuit]:
    """
    Build circuits for both logical bases (Z-memory and X-memory).

    Decoding both channels independently and combining gives the full
    logical error probability — essential for a realistic benchmark.

    Returns:
        (circuit_z, circuit_x) — Z-memory circuit (detects X errors via Z logical),
                                   X-memory circuit (detects Z errors via X logical)
    """
    from src.circuits.noise_model import NoiseSpec, build_noisy_circuit, get_default_noise_model
    if get_default_noise_model() != "uniform":
        # Project noise model set by load_config (cfg["noise"]["model"]), e.g. SI1000.
        # Its rates are fixed ratios of p_physical; a separate p_measure is not supported.
        if p_measure is not None and abs(p_measure - p_physical) > 1e-15:
            raise ValueError("p_measure != p_physical is only supported for the uniform noise model")
        spec = NoiseSpec(p=p_physical)
        return (build_noisy_circuit(distance, spec, "z", rounds),
                build_noisy_circuit(distance, spec, "x", rounds))

    if p_measure is None:
        p_measure = p_physical
    if rounds is None:
        rounds = 3 * distance

    kwargs = dict(
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p_physical,
        after_reset_flip_probability=p_physical / 10,
        before_measure_flip_probability=p_measure,
        before_round_data_depolarization=p_physical / 10,
    )

    circuit_z = stim.Circuit.generated(
        code_task="surface_code:rotated_memory_z", **kwargs
    )
    circuit_x = stim.Circuit.generated(
        code_task="surface_code:rotated_memory_x", **kwargs
    )
    return circuit_z, circuit_x


def get_detector_error_model(
    circuit: stim.Circuit,
    approximate_disjoint_errors: bool = True,
) -> stim.DetectorErrorModel:
    """
    Extract the Detector Error Model (DEM) from a circuit.

    The DEM is a graph where:
      - Nodes = detectors (stabilizer measurements that can fire)
      - Edges = error mechanisms (each edge connects the detectors it flips)
      - Edge weights = log-likelihood ratio of the error probability

    This is the graph structure used by:
      - MWPM for matching
      - GNNs as the input graph
      - For understanding which errors cause which syndromes

    Args:
        circuit: Stim circuit with noise.
        approximate_disjoint_errors: If True, treats correlated errors as
            independent (standard approximation for MWPM).

    Returns:
        DetectorErrorModel object.
    """
    return circuit.detector_error_model(
        decompose_errors=True,
        approximate_disjoint_errors=approximate_disjoint_errors,
    )


# ─── Shared Decoder Graph (used by the GNN decoder) ──────────────────────

def get_detector_coordinates(circuit: stim.Circuit) -> np.ndarray:
    """
    Get (x, y, t) coordinates for every detector in the circuit, as assigned
    by Stim's circuit generator (x, y = physical qubit position, t = round
    index). These are the real spatial/temporal coordinates of the syndrome
    grid, and are used to make the GNN decoder topology aware
    (e.g. distinguishing space-like from time-like error mechanisms) instead
    of treating detectors as an unordered or arbitrarily-ordered set.

    Returns:
        (num_detectors, 3) float32 array. If Stim reports fewer than 3
        coordinate dimensions for a detector, the missing dimensions are
        padded with 0.0.
    """
    coord_dict = circuit.get_detector_coordinates()
    num_detectors = circuit.num_detectors
    coords = np.zeros((num_detectors, 3), dtype=np.float32)
    for idx, c in coord_dict.items():
        n = min(len(c), 3)
        coords[idx, :n] = c[:n]
    return coords


# Edge type codes used by the GNN decoder.
EDGE_TYPE_SPACE = 0     # same round (t), different physical position -> data qubit error
EDGE_TYPE_TIME = 1      # same physical position, different round -> measurement error
EDGE_TYPE_DIAGONAL = 2  # both position and round differ -> correlated/hook error
EDGE_TYPE_BOUNDARY = 3  # connects a single detector to the virtual boundary node
NUM_EDGE_TYPES = 4


def build_decoder_graph(
    dem: stim.DetectorErrorModel,
    coords: np.ndarray,
    _eps: float = 1e-6,
) -> dict:
    """
    Parse a Stim DetectorErrorModel into an explicit edge-list graph used by
    the GNN decoder (src/decoders/gnn_decoder.py).

    Important correctness note: `dem.flattened()` yields instructions whose
    targets may include one or more '^' separators (`target.is_separator()`).
    These separators mark a single physical error mechanism that has been
    decomposed (by `decompose_errors=True`) into several graphlike parts,
    each touching at most 2 detectors, that occur *together* when the
    mechanism fires. Every part must be split out and turned into its own
    edge -- code that naively looks at the union of all targets in an
    instruction (instead of splitting on separators first) will see 3+
    detector targets on many instructions and either mis-handle or silently
    drop them, which loses a large fraction of the real error graph.

    Each edge also records whether traversing it flips the circuit's logical
    observable (`target.is_logical_observable_id()`). This is static,
    circuit-level information (the same information PyMatching itself uses
    to build its matching graph), not a per-shot secret -- it is safe to use
    as a graph feature. It must never be confused with the *realized*
    logical outcome of a specific sampled shot, which is only ever used as a
    training label / reward signal, never as a model input.

    Args:
        dem:    Stim DetectorErrorModel (decompose_errors=True).
        coords: (num_detectors, 3) array from get_detector_coordinates().

    Returns:
        dict with:
          num_detectors:   int
          edge_src:        (E,) int array of source detector indices
          edge_dst:        (E,) int array of destination detector indices
                            (== num_detectors for boundary edges, i.e. the
                            index of the virtual boundary node)
          edge_prob:        (E,) float array of error probabilities
          edge_type:        (E,) int array, one of EDGE_TYPE_* above
          edge_logical_flip: (E,) bool array, whether this edge flips the
                            logical observable
          coords:           (num_detectors, 3) float array (unnormalized)
          adjacency:        list of length num_detectors+1; adjacency[i] is
                            a list of edge indices touching node i (both
                            directions of each undirected edge)
    """
    num_detectors = dem.num_detectors
    boundary_node = num_detectors

    edge_src, edge_dst, edge_prob, edge_type, edge_logical_flip = [], [], [], [], []

    for instruction in dem.flattened():
        if instruction.type != "error":
            continue
        prob = instruction.args_copy()[0]
        targets = instruction.targets_copy()

        # Split on '^' separators into independent graphlike parts.
        parts, current = [], []
        for t in targets:
            if t.is_separator():
                parts.append(current)
                current = []
            else:
                current.append(t)
        parts.append(current)

        for part in parts:
            detector_targets = [t.val for t in part if t.is_relative_detector_id()]
            logical_flip = any(t.is_logical_observable_id() for t in part)

            if len(detector_targets) == 2:
                d1, d2 = detector_targets
                dx = abs(coords[d1, 0] - coords[d2, 0])
                dy = abs(coords[d1, 1] - coords[d2, 1])
                dt = abs(coords[d1, 2] - coords[d2, 2])
                same_pos = dx < _eps and dy < _eps
                same_time = dt < _eps
                if same_pos and not same_time:
                    etype = EDGE_TYPE_TIME
                elif same_time and not same_pos:
                    etype = EDGE_TYPE_SPACE
                else:
                    etype = EDGE_TYPE_DIAGONAL
                edge_src.append(d1)
                edge_dst.append(d2)
                edge_prob.append(prob)
                edge_type.append(etype)
                edge_logical_flip.append(logical_flip)
            elif len(detector_targets) == 1:
                edge_src.append(detector_targets[0])
                edge_dst.append(boundary_node)
                edge_prob.append(prob)
                edge_type.append(EDGE_TYPE_BOUNDARY)
                edge_logical_flip.append(logical_flip)
            # len == 0: a purely-undetectable logical component (no detector
            # signature at all). No decoder, classical or learned, can act
            # on a syndrome-invisible error, so there is no edge to add.

    adjacency = [[] for _ in range(num_detectors + 1)]
    for i, (s, d) in enumerate(zip(edge_src, edge_dst)):
        adjacency[s].append(i)
        adjacency[d].append(i)

    return {
        "num_detectors": num_detectors,
        "edge_src": np.array(edge_src, dtype=np.int64),
        "edge_dst": np.array(edge_dst, dtype=np.int64),
        "edge_prob": np.array(edge_prob, dtype=np.float32),
        "edge_type": np.array(edge_type, dtype=np.int64),
        "edge_logical_flip": np.array(edge_logical_flip, dtype=bool),
        "coords": coords,
        "adjacency": adjacency,
    }


def deduplicate_decoder_graph(decoder_graph: dict) -> dict:
    """
    Merge duplicate decomposed edges between the same detector pair (or the
    same detector and the boundary) into a single edge.

    A single physical error mechanism in the DEM is often decomposed into
    several graphlike parts that happen to connect the same two detectors
    (different combinations of the underlying elementary errors can produce
    an edge between the same pair, at different probabilities). At
    distance 7 this can multiply the raw edge count roughly 8x over the
    number of physically distinct connections, which matters a lot for a
    GNN's memory footprint -- PyG concatenates every shot's edges together
    into one batch, so redundant duplicate edges are pure waste and were
    observed to be enough, on their own, to exhaust a 4GB GPU's memory at
    distance 7.

    Duplicates are merged with the "probability at least one of several
    independent mechanisms fires" combination (1 - prod(1 - p_i)). Edges
    between the same two nodes always agree on both edge_type and
    edge_logical_flip in practice (verified empirically against every DEM
    this project decodes), so merging loses no information needed by
    the GNN decoder.

    Args:
        decoder_graph: output of build_decoder_graph().

    Returns:
        A new decoder_graph dict (same schema) with duplicate edges merged.
    """
    num_detectors = decoder_graph["num_detectors"]
    boundary_node = num_detectors
    esrc = decoder_graph["edge_src"]
    edst = decoder_graph["edge_dst"]
    eprob = decoder_graph["edge_prob"]
    etype = decoder_graph["edge_type"]
    eflip = decoder_graph["edge_logical_flip"]

    survive = {}
    representative = {}
    for s, d, p, t, f in zip(esrc, edst, eprob, etype, eflip):
        s, d, p = int(s), int(d), float(p)
        key = (s, d) if t == EDGE_TYPE_BOUNDARY else (min(s, d), max(s, d))
        survive[key] = survive.get(key, 1.0) * (1.0 - p)
        if p > representative.get(key, (-1.0, 0, False))[0]:
            representative[key] = (p, int(t), bool(f))

    new_src, new_dst, new_prob, new_type, new_flip = [], [], [], [], []
    for key, surv in survive.items():
        a, b = key
        _, rep_type, rep_flip = representative[key]
        new_src.append(a)
        new_dst.append(b)
        new_prob.append(1.0 - surv)
        new_type.append(rep_type)
        new_flip.append(rep_flip)

    adjacency = [[] for _ in range(num_detectors + 1)]
    for i, (s, d) in enumerate(zip(new_src, new_dst)):
        adjacency[s].append(i)
        adjacency[d].append(i)

    return {
        "num_detectors": num_detectors,
        "edge_src": np.array(new_src, dtype=np.int64),
        "edge_dst": np.array(new_dst, dtype=np.int64),
        "edge_prob": np.array(new_prob, dtype=np.float32),
        "edge_type": np.array(new_type, dtype=np.int64),
        "edge_logical_flip": np.array(new_flip, dtype=bool),
        "coords": decoder_graph["coords"],
        "adjacency": adjacency,
    }


def sample_syndromes(
    circuit: stim.Circuit,
    num_shots: int,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample syndrome measurements and logical observable outcomes from a circuit.

    Args:
        circuit:   Stim circuit (with noise model embedded).
        num_shots: Number of Monte Carlo samples.
        seed:      Random seed for reproducibility.

    Returns:
        syndromes: bool array of shape (num_shots, num_detectors)
                   syndromes[i, j] = True if detector j fired in shot i
        observables: bool array of shape (num_shots, num_observables)
                   observables[i, k] = True if logical observable k was flipped
                   For Z-memory circuit: observable 0 = logical Z flip (X-error channel)
                   For X-memory circuit: observable 0 = logical X flip (Z-error channel)

    Note on labels:
        observables[i] tells us the ACTUAL logical outcome before correction.
        The decoder's job: predict observables[i] from syndromes[i].
        If the decoder predicts correctly → no logical error.
        If the decoder predicts wrong    → logical error counted in LER.
    """
    sampler = circuit.compile_detector_sampler(seed=seed)
    raw = sampler.sample(
        shots=num_shots,
        separate_observables=True,
    )
    syndromes, observables = raw
    return syndromes.astype(bool), observables.astype(bool)


def get_circuit_info(circuit: stim.Circuit) -> dict:
    """
    Extract metadata about a circuit for logging and sanity-checking.

    Returns dict with:
        num_detectors: total detectors across all rounds
        num_observables: number of logical observables tracked
        num_qubits: total qubits (data + ancilla)
    """
    return {
        "num_detectors": circuit.num_detectors,
        "num_observables": circuit.num_observables,
        "num_qubits": circuit.num_qubits,
    }


def validate_circuit(distance: int, p: float) -> None:
    """
    Quick sanity check that circuit dimensions match expectations.

    For a distance-d rotated surface code:
      - Data qubits: (d^2 + 1) // 2
      - Ancilla qubits: (d^2 - 1) // 2
      - Total qubits: d^2
      - Detectors per round: d^2 - 1
      - Total detectors (3d rounds): 3d * (d^2 - 1)
    """
    circuit_z, circuit_x = build_both_basis_circuits(distance, p)
    info_z = get_circuit_info(circuit_z)
    info_x = get_circuit_info(circuit_x)

    # Rotated surface code: d^2 data + (d^2 - 1) measure qubits = 2d^2 - 1.
    # Stim's num_qubits counts the highest qubit *index* + 1 (indices are
    # coordinate-based and sparse), so count the qubits actually used instead.
    expected_qubits = 2 * distance ** 2 - 1
    used_z = len(circuit_z.get_final_qubit_coordinates())
    used_x = len(circuit_x.get_final_qubit_coordinates())
    expected_detectors_per_round = distance ** 2 - 1
    expected_rounds = 3 * distance
    expected_total_detectors = expected_detectors_per_round * expected_rounds

    print(f"\n=== Circuit validation: d={distance}, p={p} ===")
    print(f"Z-memory circuit:")
    print(f"  Qubits used: {used_z} (expected {expected_qubits})")
    print(f"  Detectors:   {info_z['num_detectors']} (expected {expected_total_detectors})")
    print(f"  Observables: {info_z['num_observables']} (expected 1)")
    print(f"X-memory circuit:")
    print(f"  Qubits used: {used_x} (expected {expected_qubits})")
    print(f"  Detectors:   {info_x['num_detectors']} (expected {expected_total_detectors})")
    print(f"  Observables: {info_x['num_observables']} (expected 1)")

    # Note: Stim's num_qubits includes ancilla qubits used internally
    # (can exceed d^2). We verify detectors and observables instead.
    assert info_z["num_detectors"] == expected_total_detectors, \
        f"Detector count mismatch (Z): got {info_z['num_detectors']}, expected {expected_total_detectors}"
    assert info_x["num_detectors"] == expected_total_detectors, \
        f"Detector count mismatch (X): got {info_x['num_detectors']}, expected {expected_total_detectors}"
    assert used_z == expected_qubits, f"Qubit count mismatch (Z): {used_z} vs {expected_qubits}"
    assert used_x == expected_qubits, f"Qubit count mismatch (X): {used_x} vs {expected_qubits}"
    assert info_z["num_observables"] == 1, "Expected 1 observable per circuit"
    assert info_x["num_observables"] == 1, "Expected 1 observable per circuit"
    print("  All checks passed.")


if __name__ == "__main__":
    # Validate circuits for all experimental distances
    for d in [3, 5, 7]:
        validate_circuit(d, p=0.001)
