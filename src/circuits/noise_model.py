"""
src/circuits/noise_model.py

Per-qubit, per-gate noise for rotated surface-code memory circuits, the
seven drift types D0-D6, and a divergence metric that puts every drift type
on one axis.

How it works
------------
Stim's generated circuits take one noise strength for the whole device. To
make drift *structured* (one bad qubit, readout drifting alone, a gradient,
...) we start from Stim's NOISELESS generated circuit and insert noise
channels ourselves, instruction by instruction, with a rate that can depend
on the qubit, the gate type and the round:

    after R / RX (reset)        X_ERROR / Z_ERROR       rate "reset"
    start of each round         DEPOLARIZE1 on data     rate "idle"
    after H (1-qubit Clifford)  DEPOLARIZE1             rate "gate1"
    after CX / CZ               DEPOLARIZE2 per pair    rate "gate2"
    before M / MR / MX          X_ERROR / Z_ERROR       rate "meas"
    after MR (its reset)        X_ERROR / Z_ERROR       rate "reset"

These are exactly the places Stim puts after_clifford_depolarization,
before_round_data_depolarization, before_measure_flip_probability and
after_reset_flip_probability, so with every factor = 1 the circuit has the
same detector error model as the project's existing circuits
(tests/test_noise_model.py checks this).

    rate(kind, qubit, round) = p * RATIOS[kind] * space[kind][qubit] * time(round)

D3 (bias) turns depolarizing channels into Z-biased Pauli channels;
D6 adds correlated two-qubit errors (E(p) X_a X_b and E(p) Z_a Z_b) each round.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import stim

# Rates relative to p for each noise model.
#  uniform: Stim's generated-circuit noise
#           (after_clifford_depolarization=p, before_measure_flip=p,
#           after_reset_flip=p/10, before_round_data_depolarization=p/10).
#  si1000:  superconducting-inspired model of Gidney & Fowler (2021),
#           applied layer by layer (TICK to TICK): 2-qubit gate DEPOLARIZE2(p),
#           1-qubit gate DEPOLARIZE1(p/10), idle qubit DEPOLARIZE1(p/10) per
#           layer, measurement flip 5p, reset flip 2p, and DEPOLARIZE1(2p) on
#           qubits idling during a measurement/reset layer ("res_idle").
#           Stim's generated circuits use CX + H rather than CZ, so this is
#           "SI1000-like" on the standard circuit.
RATIOS_BY_MODEL = {
    "uniform": {"gate1": 1.0, "gate2": 1.0, "meas": 1.0, "reset": 0.1, "idle": 0.1, "res_idle": 0.0},
    "si1000":  {"gate1": 0.1, "gate2": 1.0, "meas": 5.0, "reset": 2.0, "idle": 0.1, "res_idle": 2.0},
}
RATIOS = RATIOS_BY_MODEL["uniform"]          # kept for backward compatibility
KINDS = tuple(RATIOS_BY_MODEL["uniform"])

# Project-wide default noise model. load_config() sets it from cfg["noise"]["model"],
# so every circuit the project builds (data, MWPM, GNN graphs, drift types) follows it.
_DEFAULT_MODEL = "uniform"


def set_default_noise_model(model: str) -> None:
    global _DEFAULT_MODEL
    if model not in RATIOS_BY_MODEL:
        raise ValueError(f"unknown noise model {model!r}; choose from {sorted(RATIOS_BY_MODEL)}")
    _DEFAULT_MODEL = model


def get_default_noise_model() -> str:
    return _DEFAULT_MODEL

_RESETS = {"R": "X_ERROR", "RZ": "X_ERROR", "RX": "Z_ERROR"}
_MEASURES = {"M": "X_ERROR", "MZ": "X_ERROR", "MX": "Z_ERROR"}
_MEAS_RESETS = {"MR": "X_ERROR", "MRZ": "X_ERROR", "MRX": "Z_ERROR"}
_ONE_Q_CLIFFORDS = {"H", "S", "S_DAG", "SQRT_X", "SQRT_X_DAG", "SQRT_Y", "SQRT_Y_DAG", "X", "Y", "Z", "I"}
_TWO_Q = {"CX", "CNOT", "CZ", "CY", "XCZ", "YCZ", "SWAP", "ISWAP", "SQRT_XX", "SQRT_ZZ"}
_ANNOTATIONS = {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS", "TICK"}
_P_MAX = 0.5  # clamp single-event probabilities


@dataclass
class NoiseSpec:
    """Noise for one circuit. Factors default to 1 (uniform noise of strength p)."""
    p: float
    space: Dict[str, Dict[int, float]] = field(default_factory=dict)   # kind -> {qubit: factor}
    time: Optional[Callable[[int], float]] = None                       # round -> factor (all kinds)
    eta: float = 0.5                                                    # Z bias: pZ/(pX+pY); 0.5 = unbiased
    correlated: List[Tuple[int, int, float]] = field(default_factory=list)  # (q_a, q_b, prob) per round
    label: str = "uniform"
    model: str = field(default_factory=get_default_noise_model)        # "uniform" | "si1000"

    def rate(self, kind: str, q: int, r: int) -> float:
        # res_idle (SI1000 resonator idle) follows the "idle" spatial factors
        f = self.space.get(kind, {}).get(q, self.space.get("idle", {}).get(q, 1.0) if kind == "res_idle" else 1.0)
        t = self.time(r) if self.time is not None else 1.0
        return min(_P_MAX, self.p * RATIOS_BY_MODEL[self.model][kind] * f * t)


# ─── Circuit layout helpers ────────────────────────────────────────────────

def noiseless_circuit(distance: int, basis: str = "z", rounds: Optional[int] = None) -> stim.Circuit:
    rounds = rounds or 3 * distance
    return stim.Circuit.generated(f"surface_code:rotated_memory_{basis}", distance=distance, rounds=rounds).flattened()


def qubit_roles(circuit: stim.Circuit) -> Tuple[List[int], List[int], Dict[int, Tuple[float, float]]]:
    """(data qubits, measure qubits, coordinates) of a generated memory circuit."""
    data, meas = set(), set()
    for ins in circuit.flattened():
        if ins.name in _MEAS_RESETS:
            meas.update(t.value for t in ins.targets_copy())
        elif ins.name in _MEASURES:
            data.update(t.value for t in ins.targets_copy())
    coords = {q: tuple(c[:2]) for q, c in circuit.get_final_qubit_coordinates().items()}
    return sorted(data), sorted(meas), coords


def num_rounds(circuit: stim.Circuit) -> int:
    return sum(1 for ins in circuit.flattened() if ins.name in _MEAS_RESETS)


# ─── Channel emitters ──────────────────────────────────────────────────────

def _grouped(targets: Sequence, rates: Sequence[float]):
    """Group targets (or target pairs) with equal rates, preserving first-seen order."""
    groups: Dict[float, list] = {}
    for t, r in zip(targets, rates):
        if r > 0:
            groups.setdefault(round(r, 15), []).append(t)
    return groups.items()


def _biased_1q(p: float, eta: float) -> Tuple[float, float, float]:
    px = py = p / (2 * (eta + 1)); pz = p * eta / (eta + 1)
    return px, py, pz


_PAULIS_2Q = [a + b for a in "IXYZ" for b in "IXYZ"][1:]  # 15 non-identity, Stim's PAULI_CHANNEL_2 order


def _biased_2q(p: float, eta: float) -> List[float]:
    """Total probability p over the 15 two-qubit Paulis, weighted by Z bias.
    Weights f(I)=f(X)=f(Y)=1, f(Z)=2*eta, so eta = 0.5 gives the uniform DEPOLARIZE2."""
    f = {"I": 1.0, "X": 1.0, "Y": 1.0, "Z": 2 * eta}
    w = np.array([f[a] * f[b] for a, b in _PAULIS_2Q])
    return list(p * w / w.sum())


def _emit_1q_depol(out: stim.Circuit, qubits, rates, eta):
    for r, qs in _grouped(qubits, rates):
        if abs(eta - 0.5) < 1e-12:
            out.append("DEPOLARIZE1", qs, r)
        else:
            out.append("PAULI_CHANNEL_1", qs, list(_biased_1q(r, eta)))


def _emit_2q_depol(out: stim.Circuit, pairs, rates, eta):
    for r, ps in _grouped(pairs, rates):
        flat = [q for pr in ps for q in pr]
        if abs(eta - 0.5) < 1e-12:
            out.append("DEPOLARIZE2", flat, r)
        else:
            out.append("PAULI_CHANNEL_2", flat, _biased_2q(r, eta))


def _emit_flip(out: stim.Circuit, gate: str, qubits, rates):
    for r, qs in _grouped(qubits, rates):
        out.append(gate, qs, r)


# ─── Builder ───────────────────────────────────────────────────────────────

def build_noisy_circuit(distance: int, spec: NoiseSpec, basis: str = "z", rounds: Optional[int] = None) -> stim.Circuit:
    """Rotated surface-code memory circuit with the noise described by `spec`."""
    base = noiseless_circuit(distance, basis, rounds)
    if spec.model == "si1000":
        return _build_si1000(base, spec)
    data, _, _ = qubit_roles(base)
    out = stim.Circuit()
    r = 0                       # current round (0-based)
    round_start = True          # data idle noise is due before the next 1-qubit layer
    last_round = num_rounds(base) - 1

    for ins in base:
        name = ins.name
        qs = [t.value for t in ins.targets_copy()]
        if name in _ANNOTATIONS:
            out.append(ins); continue

        if name in _ONE_Q_CLIFFORDS and round_start and r <= last_round:
            _emit_1q_depol(out, data, [spec.rate("idle", q, r) for q in data], spec.eta)
            _emit_correlated(out, spec)
            round_start = False

        if name in _MEASURES:
            _emit_flip(out, _MEASURES[name], qs, [spec.rate("meas", q, min(r, last_round)) for q in qs])
            out.append(ins)
        elif name in _MEAS_RESETS:
            _emit_flip(out, _MEAS_RESETS[name], qs, [spec.rate("meas", q, r) for q in qs])
            out.append(ins)
            _emit_flip(out, _MEAS_RESETS[name], qs, [spec.rate("reset", q, r) for q in qs])
            r += 1
            round_start = True
        elif name in _RESETS:
            out.append(ins)
            _emit_flip(out, _RESETS[name], qs, [spec.rate("reset", q, r) for q in qs])
        elif name in _ONE_Q_CLIFFORDS:
            out.append(ins)
            _emit_1q_depol(out, qs, [spec.rate("gate1", q, r) for q in qs], spec.eta)
        elif name in _TWO_Q:
            out.append(ins)
            pairs = list(zip(qs[0::2], qs[1::2]))
            rates = [math.sqrt(spec.rate("gate2", a, r) * spec.rate("gate2", b, r)) for a, b in pairs]
            _emit_2q_depol(out, pairs, rates, spec.eta)
        else:
            out.append(ins)
    return out


def _emit_correlated(out: stim.Circuit, spec: NoiseSpec) -> None:
    for qa, qb, pc in spec.correlated:
        if pc > 0:
            out.append("CORRELATED_ERROR", [stim.target_x(qa), stim.target_x(qb)], pc)
            out.append("CORRELATED_ERROR", [stim.target_z(qa), stim.target_z(qb)], pc)


def _build_si1000(base: stim.Circuit, spec: NoiseSpec) -> stim.Circuit:
    """SI1000: noise per layer (TICK to TICK). Each operation gets its gate /
    measurement / reset noise; every qubit untouched in the layer idles with
    rate "idle", or "res_idle" if the layer contains a measurement or reset."""
    data, meas, _ = qubit_roles(base)
    allq = sorted(set(data) | set(meas))
    out = stim.Circuit()
    last_round = num_rounds(base) - 1
    state = {"r": 0, "round_start": True}
    moment: list = []

    def flush(tick: bool):
        ops = [i for i in moment if i.name not in _ANNOTATIONS]
        r = min(state["r"], last_round)
        if ops and state["round_start"] and state["r"] <= last_round and any(i.name in _ONE_Q_CLIFFORDS for i in ops):
            _emit_correlated(out, spec)
            state["round_start"] = False
        touched, has_mr, has_meas_reset = set(), False, False
        for ins in moment:
            name = ins.name
            qs = [t.value for t in ins.targets_copy()]
            if name in _ANNOTATIONS:
                out.append(ins); continue
            touched.update(qs)
            if name in _MEASURES:
                has_mr = True
                _emit_flip(out, _MEASURES[name], qs, [spec.rate("meas", q, r) for q in qs])
                out.append(ins)
            elif name in _MEAS_RESETS:
                has_mr = has_meas_reset = True
                _emit_flip(out, _MEAS_RESETS[name], qs, [spec.rate("meas", q, r) for q in qs])
                out.append(ins)
                _emit_flip(out, _MEAS_RESETS[name], qs, [spec.rate("reset", q, r) for q in qs])
            elif name in _RESETS:
                has_mr = True
                out.append(ins)
                _emit_flip(out, _RESETS[name], qs, [spec.rate("reset", q, r) for q in qs])
            elif name in _ONE_Q_CLIFFORDS:
                out.append(ins)
                _emit_1q_depol(out, qs, [spec.rate("gate1", q, r) for q in qs], spec.eta)
            elif name in _TWO_Q:
                out.append(ins)
                pairs = list(zip(qs[0::2], qs[1::2]))
                rates = [math.sqrt(spec.rate("gate2", a, r) * spec.rate("gate2", b, r)) for a, b in pairs]
                _emit_2q_depol(out, pairs, rates, spec.eta)
            else:
                out.append(ins)
        if ops:
            idle = [q for q in allq if q not in touched]
            kind = "res_idle" if has_mr else "idle"
            _emit_1q_depol(out, idle, [spec.rate(kind, q, r) for q in idle], spec.eta)
        if has_meas_reset:
            state["r"] += 1
            state["round_start"] = True
        if tick:
            out.append("TICK")
        moment.clear()

    for ins in base:
        if ins.name == "TICK":
            flush(True)
        else:
            moment.append(ins)
    flush(False)
    return out


def build_both_bases(distance: int, spec: NoiseSpec, rounds: Optional[int] = None) -> Tuple[stim.Circuit, stim.Circuit]:
    return build_noisy_circuit(distance, spec, "z", rounds), build_noisy_circuit(distance, spec, "x", rounds)


# ─── Drift types D0-D6 ─────────────────────────────────────────────────────
# Each returns a NoiseSpec for the drifted device, starting from uniform p.
# Space factors use the qubit layout of the distance-d code.

def _layout(distance: int):
    return qubit_roles(noiseless_circuit(distance, "z", 1))


def d0_global(p: float, scale: float) -> NoiseSpec:
    """D0: every error rate x scale (the original uniform sweep; control)."""
    return NoiseSpec(p=p * scale, label=f"D0 global x{scale:g}")


def d1_readout(p: float, distance: int, meas_scale: float, gate_scale: float = 1.0) -> NoiseSpec:
    """D1: measurement error drifts separately from gate errors."""
    data, meas, _ = _layout(distance)
    allq = data + meas
    return NoiseSpec(p=p, space={"meas": {q: meas_scale for q in allq},
                                  "gate1": {q: gate_scale for q in allq}, "gate2": {q: gate_scale for q in allq},
                                  "idle": {q: gate_scale for q in allq}},
                     label=f"D1 readout x{meas_scale:g}, gates x{gate_scale:g}")


def d2_hotspot(p: float, distance: int, factor: float, k: int = 1, seed: int = 0,
               qubits: Optional[Sequence[int]] = None) -> NoiseSpec:
    """D2: k qubits (a TLS defect or bad coupler) have every error rate x factor.
    Default choice: the k qubits closest to the patch centre (deterministic), or
    random with seed if seed > 0."""
    data, meas, coords = _layout(distance)
    allq = data + meas
    if qubits is None:
        if seed:
            qubits = list(np.random.default_rng(seed).choice(allq, size=k, replace=False))
        else:
            cx = np.mean([coords[q][0] for q in allq]); cy = np.mean([coords[q][1] for q in allq])
            qubits = sorted(allq, key=lambda q: ((coords[q][0] - cx) ** 2 + (coords[q][1] - cy) ** 2, q))[:k]
    hot = {int(q): factor for q in qubits}
    return NoiseSpec(p=p, space={kd: dict(hot) for kd in KINDS},
                     label=f"D2 hotspot x{factor:g} on {len(hot)} qubit(s)")


def d3_bias(p: float, eta: float) -> NoiseSpec:
    """D3: depolarizing channels become Z-biased, eta = pZ/(pX+pY) (0.5 = unbiased).
    Total error probability per channel is unchanged."""
    return NoiseSpec(p=p, eta=eta, label=f"D3 bias eta={eta:g}")


def d4_gradient(p: float, distance: int, strength: float, axis: int = 0) -> NoiseSpec:
    """D4: error rate varies linearly across the patch, factor from 1-strength to 1+strength
    (mean factor 1, so the average noise is unchanged; only its spatial structure drifts)."""
    if not 0 <= strength < 1:
        raise ValueError("strength must be in [0, 1)")
    data, meas, coords = _layout(distance)
    allq = data + meas
    vals = np.array([coords[q][axis] for q in allq], dtype=float)
    lo, hi = vals.min(), vals.max()
    fac = {q: 1 + strength * (2 * (coords[q][axis] - lo) / (hi - lo) - 1) for q in allq}
    return NoiseSpec(p=p, space={kd: dict(fac) for kd in KINDS}, label=f"D4 gradient +/-{strength:g}")


def d5_intra_run(p: float, distance: int, end_scale: float, mode: str = "linear",
                 rounds: Optional[int] = None) -> NoiseSpec:
    """D5: rates change during the run: linearly from 1x (first round) to end_scale
    (last round), or a step to end_scale halfway."""
    R = rounds or 3 * distance
    if mode == "linear":
        tf = lambda r: 1 + (end_scale - 1) * (min(r, R - 1) / max(1, R - 1))
    elif mode == "step":
        tf = lambda r: end_scale if r >= R // 2 else 1.0
    else:
        raise ValueError("mode must be 'linear' or 'step'")
    return NoiseSpec(p=p, time=tf, label=f"D5 {mode} to x{end_scale:g}")


def d6_correlated(p: float, distance: int, p_corr: float, n_pairs: int = 2, seed: int = 0) -> NoiseSpec:
    """D6: new correlated errors (crosstalk) on n_pairs neighbouring data-qubit pairs:
    each round, XX and ZZ on each pair with probability p_corr."""
    data, _, coords = _layout(distance)
    pairs = [(a, b) for i, a in enumerate(data) for b in data[i + 1:]
             if abs(coords[a][0] - coords[b][0]) + abs(coords[a][1] - coords[b][1]) <= 2.0 + 1e-9]
    rng = np.random.default_rng(seed)
    pick = [pairs[i] for i in rng.choice(len(pairs), size=min(n_pairs, len(pairs)), replace=False)]
    return NoiseSpec(p=p, correlated=[(int(a), int(b), p_corr) for a, b in pick],
                     label=f"D6 {len(pick)} correlated pair(s), p_corr={p_corr:g}")


# ─── Divergence between error models ───────────────────────────────────────

def dem_errors(circuit: stim.Circuit) -> Dict[Tuple[frozenset, frozenset], float]:
    """Error mechanisms of a circuit's detector error model: (detectors, observables) -> probability.
    Mechanisms with identical symptoms are merged (independent combination)."""
    dem = circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True).flattened()
    out: Dict[Tuple[frozenset, frozenset], float] = {}
    for ins in dem:
        if ins.type != "error":
            continue
        p = ins.args_copy()[0]
        dets = frozenset(t.val for t in ins.targets_copy() if t.is_relative_detector_id())
        obs = frozenset(t.val for t in ins.targets_copy() if t.is_logical_observable_id())
        key = (dets, obs)
        q = out.get(key, 0.0)
        out[key] = q + p - 2 * q * p   # XOR-combination of independent flips
    return out


def kl_divergence(true_circuit: stim.Circuit, model_circuit: stim.Circuit, eps: float = 1e-12) -> float:
    """
    Drift size: KL divergence D(true || model) summed over error mechanisms,
    treating each mechanism as an independent Bernoulli event. 0 when the
    decoder's model matches the device; grows with any kind of mismatch, so all
    drift types share one axis.
    """
    a, b = dem_errors(true_circuit), dem_errors(model_circuit)
    total = 0.0
    for key in set(a) | set(b):
        p = min(max(a.get(key, 0.0), eps), 1 - eps)
        q = min(max(b.get(key, 0.0), eps), 1 - eps)
        total += p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
    return total


def drift_divergence(distance: int, p_train: float, drifted: NoiseSpec, rounds: Optional[int] = None) -> float:
    """KL(drifted || training) for the Z-memory circuit, summed with the X-memory circuit."""
    train = NoiseSpec(p=p_train)
    return sum(kl_divergence(build_noisy_circuit(distance, drifted, b, rounds),
                             build_noisy_circuit(distance, train, b, rounds)) for b in ("z", "x"))


def _weight(p: float, eps: float = 1e-12) -> float:
    p = min(max(p, eps), 1 - eps)
    return math.log((1 - p) / p)


def matching_weight_shift(true_circuit: stim.Circuit, model_circuit: stim.Circuit, eps: float = 1e-12) -> float:
    """
    Second drift-size measure: how wrong the decoder's matching weights
    w = ln((1-p)/p) are, on average, for the errors that actually happen.

        shift = sum_i p_true_i |w_true_i - w_model_i| / sum_i p_true_i w_model_i

    0 with no drift; 0.1 means the weights the decoder uses are off by ~10% on
    the typical error. Unlike KL it does not grow with the total amount of noise
    (rescaling every rate by the same factor shifts weights by a fixed amount),
    so it separates "how much noise" from "how wrong the model is".
    """
    a, b = dem_errors(true_circuit), dem_errors(model_circuit)
    num = den = 0.0
    for key, p in a.items():
        wm = _weight(b.get(key, 0.0), eps)
        num += p * abs(_weight(p, eps) - wm)
        den += p * wm
    return num / den if den else 0.0


def drift_metrics(distance: int, p_train: float, drifted: NoiseSpec, rounds: Optional[int] = None) -> Dict[str, float]:
    """Both drift-size measures (z + x memory circuits): {'kl': ..., 'weight_shift': ...}.
    weight_shift is the mean of the two bases."""
    train = NoiseSpec(p=p_train)
    kl = ws = 0.0
    for b in ("z", "x"):
        t = build_noisy_circuit(distance, drifted, b, rounds)
        m = build_noisy_circuit(distance, train, b, rounds)
        kl += kl_divergence(t, m)
        ws += matching_weight_shift(t, m) / 2
    return {"kl": kl, "weight_shift": ws}


# ─── Registry: one entry point for every drift type ────────────────────────
# name -> (builder, swept parameter, default levels, identity level)
# builder(p, distance, level, **extra) -> NoiseSpec. The identity level is the
# value at which the device equals the training device (no drift).

DRIFT_TYPES = {
    "d0_global":     (lambda p, d, v, **kw: d0_global(p, v),                 "scale",      [0.5, 1, 2, 3, 5, 7, 10], 1.0),
    "d1_readout":    (lambda p, d, v, **kw: d1_readout(p, d, v, **kw),       "meas_scale", [1, 2, 3, 5, 10, 20],     1.0),
    "d2_hotspot":    (lambda p, d, v, **kw: d2_hotspot(p, d, v, **kw),       "factor",     [1, 2, 5, 10, 20, 50],    1.0),
    "d3_bias":       (lambda p, d, v, **kw: d3_bias(p, v),                   "eta",        [0.5, 1, 3, 10, 30, 100], 0.5),
    "d4_gradient":   (lambda p, d, v, **kw: d4_gradient(p, d, v, **kw),      "strength",   [0, 0.2, 0.4, 0.6, 0.8, 0.95], 0.0),
    "d5_intra_run":  (lambda p, d, v, **kw: d5_intra_run(p, d, v, **kw),     "end_scale",  [1, 2, 3, 5, 10],         1.0),
    "d6_correlated": (lambda p, d, v, **kw: d6_correlated(p, d, v, **kw),    "p_corr",     [0, 0.0002, 0.0005, 0.001, 0.002, 0.005], 0.0),
}


def make_drift_spec(name: str, p_train: float, distance: int, level: float, **extra) -> NoiseSpec:
    """NoiseSpec for drift type `name` at `level` (extra kwargs go to the builder,
    e.g. k=2 for d2_hotspot, mode='step' for d5_intra_run)."""
    if name not in DRIFT_TYPES:
        raise KeyError(f"unknown drift type {name!r}; choose from {sorted(DRIFT_TYPES)}")
    return DRIFT_TYPES[name][0](p_train, distance, level, **extra)


def drift_levels(name: str, cfg: Optional[dict] = None) -> List[float]:
    """Levels for a drift type: cfg['structured_drift'][name]['levels'] if set, else the default."""
    try:
        return list(cfg["structured_drift"][name]["levels"])
    except (TypeError, KeyError):
        return list(DRIFT_TYPES[name][2])


def drift_extra(name: str, cfg: Optional[dict] = None) -> dict:
    """Extra builder kwargs from cfg['structured_drift'][name] (everything except 'levels')."""
    try:
        return {k: v for k, v in cfg["structured_drift"][name].items() if k != "levels"}
    except (TypeError, KeyError):
        return {}
