"""
src/hardware/google_qec.py

Public Google surface-code memory data (Zenodo), as released with
  - "Quantum error correction below the surface code threshold" (Willow, 2024):
    google_72Q_surface_code_d3_d5_set1 -- samples 05-20 were taken one after another over ~15 h;
  - "Reinforcement learning control of quantum error correction" (2025):
    surface_code_distance_3_5_7 -- traditional calibration vs calibration + RL fine-tuning.

Both use the same leaf layout (one decoding instance per directory):

    <leaf>/circuit_ideal.stim, circuit_noisy_si1000.stim, detection_events.b8,
           obs_flips_actual.b8, metadata.json,
           decoding_results/<pathway>/{error_model.dem, obs_flips_predicted.b8}

Only leaf files are read, so any parent layout works; discover() records the path
components above the leaf: <group>/<patch>/<basis>/r<rounds>, where group is the sample
(Willow) or the calibration condition (RL control).

Decoders reuse the benchmark's matching code, so hardware and simulation are decoded alike:
  - prior MWPM: conflict-aware matching graph of a DEM (SI1000 circuit or a Google pathway DEM);
  - adaptive MWPM: that graph's structure with edge probabilities re-estimated from detection
    events (pairwise estimator + prior strength n0);
  - correlated MWPM: PyMatching correlated matching on a DEM's hyperedges.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
import pymatching
import stim

from src.decoders.mwpm_decoder import matching_from_dem
from src.decoders.adaptive_mwpm import graph_structure, estimate_edge_probs, build_matching

ENV_ROOT = "GOOGLE_QEC_DATA"
_ROUNDS_RE = re.compile(r"^r(\d+)$")


@dataclass(frozen=True)
class Leaf:
    path: str
    group: str        # sample_XX (Willow set) or calibration condition (RL control set)
    patch: str        # e.g. d3_at_q5_5 / d3_0+4j
    basis: str        # X | Z
    rounds: int
    distance: int
    shots: int


def default_root(root: Optional[str] = None) -> str:
    root = root or os.environ.get(ENV_ROOT)
    if not root:
        raise ValueError(f"Give --root or set ${ENV_ROOT} to the folder that holds the Google dataset")
    return root


def discover(root: str, groups=None, patches=None, bases=None, rounds=None) -> list:
    """Every decoding instance (directory holding metadata.json) under root, optionally filtered.
    Filters prune the walk early, which matters on slow or synced drives."""
    want = {"g": set(groups) if groups else None, "p": set(patches) if patches else None,
            "b": {b.upper() for b in bases} if bases else None, "r": set(int(r) for r in rounds) if rounds else None}
    leaves = []
    root = os.path.normpath(root)
    for dirpath, dirnames, filenames in os.walk(root):
        if "decoding_results" in dirnames:
            dirnames.remove("decoding_results")
        rel = os.path.relpath(dirpath, root).split(os.sep)
        # prune by name where the level is recognisable
        keep = []
        for d in dirnames:
            m = _ROUNDS_RE.match(d)
            if m and want["r"] is not None and int(m.group(1)) not in want["r"]:
                continue
            if d.upper() in ("X", "Z") and want["b"] is not None and d.upper() not in want["b"]:
                continue
            keep.append(d)
        dirnames[:] = keep
        if "metadata.json" not in filenames:
            continue
        parts = os.path.normpath(dirpath).split(os.sep)
        m = _ROUNDS_RE.match(parts[-1])
        if not m or len(parts) < 4:
            continue
        group, patch, basis = parts[-4], parts[-3], parts[-2].upper()
        if (want["g"] is not None and group not in want["g"]) or (want["p"] is not None and patch not in want["p"]):
            continue
        with open(os.path.join(dirpath, "metadata.json")) as f:
            meta = json.load(f)
        dist = meta.get("distance")
        if dist is None:
            dm = re.match(r"d(\d+)", patch)
            dist = int(dm.group(1)) if dm else -1
        leaves.append(Leaf(path=dirpath, group=group, patch=patch, basis=basis, rounds=int(m.group(1)),
                           distance=int(dist), shots=int(meta.get("shots", -1))))
    leaves.sort(key=lambda l: (l.group, l.patch, l.basis, l.rounds))
    return leaves


@lru_cache(maxsize=32)
def _circuit(path: str) -> stim.Circuit:
    return stim.Circuit.from_file(path)


def load_shots(leaf_path: str):
    """(detection events (shots, n_det) bool, actual observable flips (shots,) bool)."""
    c = _circuit(os.path.join(leaf_path, "circuit_ideal.stim"))
    dets = stim.read_shot_data_file(path=os.path.join(leaf_path, "detection_events.b8"), format="b8",
                                    num_detectors=c.num_detectors, bit_packed=False)
    obs = stim.read_shot_data_file(path=os.path.join(leaf_path, "obs_flips_actual.b8"), format="b8",
                                   num_observables=c.num_observables, bit_packed=False)
    return dets.astype(bool), obs[:, 0].astype(bool)


def pathways(leaf_path: str) -> list:
    d = os.path.join(leaf_path, "decoding_results")
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def prior_dem(leaf_path: str, prior: str = "si1000") -> stim.DetectorErrorModel:
    """'si1000' -> DEM of circuit_noisy_si1000.stim; anything else -> that decoding_results pathway's DEM."""
    if prior == "si1000":
        c = _circuit(os.path.join(leaf_path, "circuit_noisy_si1000.stim"))
        return drop_zero_errors(c.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True))
    return drop_zero_errors(stim.DetectorErrorModel.from_file(
        os.path.join(leaf_path, "decoding_results", prior, "error_model.dem")))


def drop_zero_errors(dem: stim.DetectorErrorModel) -> stim.DetectorErrorModel:
    """Remove error mechanisms with probability 0 (some released DEMs, e.g. the frequency-calibrated
    Tesseract prior, list them); they carry no information and give infinite matching weights."""
    out = stim.DetectorErrorModel()
    for ins in dem.flattened():
        if ins.type == "error" and ins.args_copy()[0] <= 0:
            continue
        out.append(ins)
    return out


def google_predictions(leaf_path: str, pathway: str) -> np.ndarray:
    c = _circuit(os.path.join(leaf_path, "circuit_ideal.stim"))
    p = stim.read_shot_data_file(path=os.path.join(leaf_path, "decoding_results", pathway, "obs_flips_predicted.b8"),
                                 format="b8", num_observables=c.num_observables, bit_packed=False)
    return p[:, 0].astype(bool)


# ── decoders ──────────────────────────────────────────────────────────────────

def mwpm(dem: stim.DetectorErrorModel) -> pymatching.Matching:
    return matching_from_dem(dem)


def drop_undecomposed_hyperedges(dem: stim.DetectorErrorModel):
    """Remove error mechanisms that touch > 2 detectors with no '^' decomposition into graph-like parts
    (e.g. the Tesseract hypergraph prior of the RL-control set). Returns (dem, dropped probability mass
    as a fraction of the total)."""
    out = stim.DetectorErrorModel()
    dropped = total = 0.0
    for ins in dem.flattened():
        if ins.type == "error":
            p = ins.args_copy()[0]
            total += p
            comps, cur = [], 0
            for t in ins.targets_copy():
                if t.is_separator():
                    comps.append(cur)
                    cur = 0
                elif t.is_relative_detector_id():
                    cur += 1
            comps.append(cur)
            if max(comps) > 2:
                dropped += p
                continue
        out.append(ins)
    return out, (dropped / total if total else 0.0)


def correlated_mwpm(dem: stim.DetectorErrorModel) -> pymatching.Matching:
    """Correlated matching. A DEM with undecomposed hyperedges (not supported by PyMatching's
    correlations) is used without them, with a warning giving the dropped probability mass."""
    try:
        return pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    except ValueError as e:
        if "undecomposed" not in str(e):
            raise
        clean, frac = drop_undecomposed_hyperedges(dem)
        print(f"  [note] correlated matching: dropped undecomposed hyperedges ({100 * frac:.1f}% of the "
              f"error probability)", flush=True)
        return pymatching.Matching.from_detector_error_model(clean, enable_correlations=True)


def decode(matcher: pymatching.Matching, dets: np.ndarray, correlated: bool = False) -> np.ndarray:
    kw = {"enable_correlations": True} if correlated else {}
    return np.asarray(matcher.decode_batch(dets, **kw))[:, 0].astype(bool)


class Adaptive:
    """Matching graph of a prior DEM; edge probabilities re-estimated from detection events,
    p = (N * estimate + n0 * prior) / (N + n0).

    prior_probs replaces the DEM's edge probabilities as the prior (same edge order), e.g. the
    probabilities estimated on an earlier experiment, to recalibrate starting from a frozen decoder."""

    def __init__(self, dem: stim.DetectorErrorModel, n0: float = 1e3, prior_probs=None):
        self.dem = dem
        self.structure = graph_structure(matching_from_dem(dem))
        self.dem_prior = np.array([e[3] for e in self.structure])
        self.prior = self.dem_prior.copy() if prior_probs is None else np.asarray(prior_probs, float).copy()
        self.n0 = float(n0)
        self.probs = self.prior.copy()
        self.n_calib = 0

    def calibrate(self, dets: np.ndarray) -> "Adaptive":
        n = len(dets)
        if n:
            self.probs = (n * estimate_edge_probs(dets, self.structure) + self.n0 * self.prior) / (n + self.n0)
        self.n_calib = n
        return self

    def matcher(self) -> pymatching.Matching:
        return build_matching(self.structure, self.probs)

    def correlated_matcher(self) -> pymatching.Matching:
        """Correlated matching on the prior DEM re-weighted by the calibrated edge probabilities."""
        return correlated_mwpm(reweighted_dem(self.dem, self.structure, self.dem_prior, self.probs))


def _edge_key(dets) -> tuple:
    return (dets[0], -1) if len(dets) == 1 else (min(dets), max(dets))


def reweighted_dem(dem: stim.DetectorErrorModel, structure, prior, probs) -> stim.DetectorErrorModel:
    """Scale every error mechanism of dem by how much its graph edges changed: each decomposed
    component (1-2 detectors) maps to a matching edge with ratio probs/prior; the mechanism's
    probability is multiplied by the geometric mean of its components' ratios (capped below 0.5).
    Keeps the hyperedge structure that correlated matching needs, with calibrated strengths."""
    ratio = {}
    for (i, j, _, _), p0, p1 in zip(structure, prior, probs):
        ratio[(i, j) if j == -1 else (min(i, j), max(i, j))] = p1 / max(p0, 1e-15)
    out = stim.DetectorErrorModel()
    for ins in dem.flattened():
        if ins.type != "error":
            out.append(ins)
            continue
        comps, cur = [], []
        for t in ins.targets_copy():
            if t.is_separator():
                comps.append(cur)
                cur = []
            elif t.is_relative_detector_id():
                cur.append(t.val)
        comps.append(cur)
        rs = [ratio[k] for k in (_edge_key(sorted(c)) for c in comps if 1 <= len(c) <= 2) if k in ratio]
        p = ins.args_copy()[0]
        if rs:
            p = float(min(p * np.exp(np.mean(np.log(rs))), 0.499))
        out.append(stim.DemInstruction("error", [p], ins.targets_copy()))
    return out


def weight_shift(p_true, p_model, eps: float = 1e-12) -> float:
    """Edge-level matching-weight shift (same form as noise_model.matching_weight_shift):
    sum p_true |w_true - w_model| / sum p_true w_model, with w = ln((1-p)/p)."""
    pt = np.clip(np.asarray(p_true, float), eps, 0.5 - 1e-9)
    pm = np.clip(np.asarray(p_model, float), eps, 0.5 - 1e-9)
    wt, wm = np.log((1 - pt) / pt), np.log((1 - pm) / pm)
    return float(np.sum(pt * np.abs(wt - wm)) / np.sum(pt * wm))


def split_halves(n: int, seed: int = 0):
    """Fixed random split of shot indices into a calibration half and a test half."""
    idx = np.random.default_rng(seed).permutation(n)
    return np.sort(idx[: n // 2]), np.sort(idx[n // 2:])


def fit_error_per_cycle(rounds, ler):
    """Fit 1 - 2*LER(r) = A * (1 - 2*eps)^r by least squares on the log; returns (eps, A)."""
    r = np.asarray(rounds, float)
    f = 1 - 2 * np.asarray(ler, float)
    ok = f > 0
    if ok.sum() < 2:
        return float("nan"), float("nan")
    slope, icpt = np.polyfit(r[ok], np.log(f[ok]), 1)
    return float((1 - np.exp(slope)) / 2), float(np.exp(icpt))
