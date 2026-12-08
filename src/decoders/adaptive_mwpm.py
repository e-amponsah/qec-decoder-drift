"""
src/decoders/adaptive_mwpm.py

Adaptive (recalibrated) MWPM: the middle rung of the classical calibration
ladder (frozen -> adaptive -> oracle).

The decoder keeps the matching-graph STRUCTURE of the training model (which
detectors an error can connect, and which logical it flips) and re-estimates
every edge probability from N calibration shots of the drifted device, using
detection events only, so it needs no knowledge of the true errors and can run
on hardware data.

Estimator (Spitz et al., npj QI 4, 2018; Google Quantum AI, Nature 595, 2021):
for an edge between detectors i and j,

    p_ij = 1/2 - 1/2 sqrt(1 - 4(<x_i x_j> - <x_i><x_j>) / (1 - 2<x_i> - 2<x_j> + 4<x_i x_j>))

and a boundary edge takes whatever firing probability of detector i is not
explained by its other edges:

    1 - 2<x_i> = (1 - 2 p_i,boundary) * prod_j (1 - 2 p_ij)

With few shots the raw estimate is noisy (rare edges get zero counts and huge
weights), so it is shrunk toward the training model:

    p = (N * p_est + n0 * p_train) / (N + n0)

n0 ("prior strength", in shots) sets how much data it takes before the
calibration overrides the training model. N -> infinity recovers the raw
estimate; N = 0 is the frozen decoder.

Limitation by design: only edge WEIGHTS change. New error mechanisms whose
syndrome collides with an existing edge but flip a different logical (drift
D6) cannot be fixed by reweighting; that needs a structure update.
"""
from typing import Optional, Tuple

import numpy as np
import pymatching

from src.circuits.surface_code import build_both_basis_circuits, get_detector_error_model
from src.decoders.mwpm_decoder import MWPMDecoder, matching_from_dem


def graph_structure(matching: pymatching.Matching):
    """[(i, j or -1, fault_ids, p_train)] for every edge of a matching graph."""
    out = []
    for u, v, d in matching.edges():
        out.append((u, -1 if v is None else v, set(d.get("fault_ids", set())), d["error_probability"]))
    return out


def estimate_edge_probs(dets: np.ndarray, structure, floor: float = 1e-7, chunk: int = 50_000) -> np.ndarray:
    """Raw pairwise-correlation estimate of every edge probability (same order as structure).

    Detector means and pair co-firing rates are accumulated in chunks of `chunk` shots, so
    memory stays ~chunk x n_pairs regardless of the number of calibration shots (10^6 shots
    at d=5 would otherwise need ~25 GB)."""
    dets = np.asarray(dets)
    n, n_det = dets.shape
    pair_idx = [k for k, (i, j, _, _) in enumerate(structure) if j >= 0]
    I = np.array([structure[k][0] for k in pair_idx], dtype=int)
    J = np.array([structure[k][1] for k in pair_idx], dtype=int)
    s1 = np.zeros(n_det, dtype=np.float64)
    s2 = np.zeros(len(pair_idx), dtype=np.float64)
    for a in range(0, n, chunk):
        x = dets[a:a + chunk].astype(np.float32)
        s1 += x.sum(0, dtype=np.float64)
        if len(pair_idx):
            s2 += np.einsum("ni,ni->i", x[:, I], x[:, J], dtype=np.float64)
    mean = s1 / n
    est = np.zeros(len(structure))
    if len(pair_idx):
        xij = s2 / n
        num = 4 * (xij - mean[I] * mean[J])
        den = 1 - 2 * mean[I] - 2 * mean[J] + 4 * xij
        arg = 1 - num / np.where(den > 1e-12, den, 1e-12)
        est[pair_idx] = 0.5 - 0.5 * np.sqrt(np.clip(arg, 0.0, 1.0))
    est = np.clip(est, floor, 0.5 - 1e-6)
    prod = np.ones(n_det)
    for k in pair_idx:
        i, j = structure[k][0], structure[k][1]
        prod[i] *= 1 - 2 * est[k]
        prod[j] *= 1 - 2 * est[k]
    for k, (i, j, _, _) in enumerate(structure):
        if j == -1:
            est[k] = 0.5 * (1 - (1 - 2 * mean[i]) / max(prod[i], 1e-12))
    return np.clip(est, floor, 0.5 - 1e-6)


def build_matching(structure, probs) -> pymatching.Matching:
    m = pymatching.Matching()
    for (i, j, fids, _), p in zip(structure, probs):
        w = float(np.log((1 - p) / p))
        if j == -1:
            m.add_boundary_edge(i, fault_ids=fids, weight=w, error_probability=float(p))
        else:
            m.add_edge(i, j, fault_ids=fids, weight=w, error_probability=float(p))
    return m


class AdaptiveMWPMDecoder(MWPMDecoder):
    """
    MWPM with edge probabilities recalibrated from calibration shots.

        dec = AdaptiveMWPMDecoder(distance=3, p_train=0.001, n0=1000)
        dec.calibrate(calib_syndromes_z, calib_syndromes_x)
        dec.evaluate(...)          # same interface as MWPMDecoder

    Before calibrate() it is identical to the frozen decoder.
    """

    def __init__(self, distance: int, p_train: float, n0: float = 1e3, rounds: Optional[int] = None):
        self.distance, self.p_train, self.p_measure_train, self.n0 = distance, p_train, p_train, float(n0)
        self.correlated = False
        cz, cx = build_both_basis_circuits(distance=distance, p_physical=p_train, p_measure=p_train,
                                           **({"rounds": rounds} if rounds else {}))
        self._structure = {}
        for b, c in (("z", cz), ("x", cx)):
            self._structure[b] = graph_structure(matching_from_dem(get_detector_error_model(c)))
        self.matcher_z = build_matching(self._structure["z"], [s[3] for s in self._structure["z"]])
        self.matcher_x = build_matching(self._structure["x"], [s[3] for s in self._structure["x"]])
        self.n_calib = 0
        self.label = f"adaptive_n0={n0:g}"

    def calibrated_probs(self, dets: np.ndarray, basis: str) -> np.ndarray:
        s = self._structure[basis]
        N = len(dets)
        prior = np.array([e[3] for e in s])
        if N == 0:
            return prior
        return (N * estimate_edge_probs(dets, s) + self.n0 * prior) / (N + self.n0)

    def calibrate(self, calib_z: np.ndarray, calib_x: np.ndarray) -> "AdaptiveMWPMDecoder":
        self.matcher_z = build_matching(self._structure["z"], self.calibrated_probs(calib_z, "z"))
        self.matcher_x = build_matching(self._structure["x"], self.calibrated_probs(calib_x, "x"))
        self.n_calib = len(calib_z)
        return self

    def edge_prob_dict(self, basis: str, probs=None) -> dict:
        """{(i, j): p} / {(i, -1): p} for the current (or given) probabilities,
        e.g. to give a GNN the same calibration information (GNN.set_edge_probs)."""
        m = self.matcher_z if basis == "z" else self.matcher_x
        if probs is None:
            return {((u, -1) if v is None else (min(u, v), max(u, v))): d["error_probability"]
                    for u, v, d in m.edges()}
        return {((i, -1) if j == -1 else (min(i, j), max(i, j))): float(p)
                for (i, j, _, _), p in zip(self._structure[basis], probs)}
