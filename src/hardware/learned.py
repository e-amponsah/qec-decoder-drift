"""
src/hardware/learned.py

A learned (GNN) decoder for one Google hardware experiment, built on Google's own circuit, so a learned
decoder can be pre-trained in simulation, fine-tuned on real detection events and then exposed to the
device's real drift (scripts/run_hardware_finetune.py).

Reuses the benchmark's GNN pieces unchanged (GNNDecoder, build_decoder_graph, deduplicate_decoder_graph,
_precompute_graph_tensors, make_graph_batch); only the circuit comes from the dataset instead of our own
surface-code generator. One model per basis experiment (Google's X and Z memory runs are separate circuits).

  - scale_circuit_noise(circuit, s): every noise probability in a circuit times s (noise-range training).
  - CircuitStream: fresh simulated shots of a circuit, optionally with the noise scale drawn per pool member.
  - HardwareGNN: graph + model; train_steps(), logits(), ler().
"""
from __future__ import annotations

import copy
import math
from typing import Iterator, Optional

import numpy as np
import stim
import torch
import torch.nn.functional as F

from src.circuits.surface_code import get_detector_coordinates, build_decoder_graph, deduplicate_decoder_graph
from src.decoders.gnn_decoder import GNNDecoder, _precompute_graph_tensors, make_graph_batch

NOISE_GATES = {"DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Y_ERROR", "Z_ERROR", "PAULI_CHANNEL_1",
               "PAULI_CHANNEL_2", "E", "ELSE_CORRELATED_ERROR", "HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"}
NOISY_MEASURE = {"M", "MX", "MY", "MZ", "MR", "MRX", "MRY", "MRZ", "MPP"}


def scale_circuit_noise(circuit: stim.Circuit, s: float) -> stim.Circuit:
    """Copy of circuit with every noise-channel probability (and noisy-measurement flip probability)
    multiplied by s. Channels whose probabilities would sum past their limit are capped."""
    out = stim.Circuit()
    for ins in circuit:
        if isinstance(ins, stim.CircuitRepeatBlock):
            out.append(stim.CircuitRepeatBlock(ins.repeat_count, scale_circuit_noise(ins.body_copy(), s)))
            continue
        args = ins.gate_args_copy()
        if args and (ins.name in NOISE_GATES or ins.name in NOISY_MEASURE):
            new = [a * s for a in args]
            if ins.name.startswith("PAULI_CHANNEL") and sum(new) > 0.75:
                new = [a * 0.75 / sum(new) for a in new]
            new = [min(a, 0.5) for a in new]
            if ins.name == "DEPOLARIZE1":
                new = [min(a, 0.75) for a in new]
            if ins.name == "DEPOLARIZE2":
                new = [min(a, 15 / 16) for a in new]
            out.append(stim.CircuitInstruction(ins.name, ins.targets_copy(), new))
        else:
            out.append(ins)
    return out


def match_noise_scale(circuit: stim.Circuit, target_det_rate: float, shots: int = 20_000, seed: int = 0,
                      lo: float = 0.1, hi: float = 10.0, iters: int = 14) -> float:
    """Noise scale s for which scale_circuit_noise(circuit, s) fires detectors at target_det_rate
    (bisection on log s; the rate rises monotonically with s)."""
    for _ in range(iters):
        mid = float(np.sqrt(lo * hi))
        d = scale_circuit_noise(circuit, mid).compile_detector_sampler(seed=seed).sample(shots)
        lo, hi = (mid, hi) if d.mean() < target_det_rate else (lo, mid)
    return float(np.sqrt(lo * hi))


class CircuitStream:
    """Fresh simulated shots of one circuit. scale_range=(lo, hi) draws a noise scale log-uniformly per
    pool member each refresh (noise-range training); None = the circuit as given."""

    def __init__(self, circuit: stim.Circuit, scale_range=None, pool_size: int = 8, seed: int = 0):
        self.circuit, self.scale_range = circuit, scale_range
        self.pool_size = pool_size if scale_range else 1
        self.rng = np.random.default_rng(seed)
        self.samplers = []
        self.refresh()

    def refresh(self):
        self.samplers = []
        for _ in range(self.pool_size):
            if self.scale_range:
                lo, hi = self.scale_range
                c = scale_circuit_noise(self.circuit, float(np.exp(self.rng.uniform(np.log(lo), np.log(hi)))))
            else:
                c = self.circuit
            self.samplers.append(c.compile_detector_sampler(seed=int(self.rng.integers(0, 2**62))))

    def sample(self, n: int):
        """(dets (n, D) bool, obs (n,) bool), spread evenly over the pool."""
        per = np.full(len(self.samplers), n // len(self.samplers))
        per[: n % len(self.samplers)] += 1
        d, o = [], []
        for s, k in zip(self.samplers, per):
            if k:
                dd, oo = s.sample(int(k), separate_observables=True)
                d.append(dd); o.append(oo[:, 0])
        dets, obs = np.concatenate(d), np.concatenate(o)
        p = self.rng.permutation(n)
        return dets[p], obs[p]


class HardwareGNN:
    """GNN decoder for one experiment's circuit (one basis). The input graph and its edge probabilities
    come from the given noisy circuit's DEM (e.g. Google's circuit_noisy_si1000.stim)."""

    def __init__(self, noisy_circuit: stim.Circuit, hidden_dim: int = 128, num_layers: int = 8, heads: int = 4,
                 dropout: float = 0.1, device: str = "cpu", prob_feature: str = "raw"):
        dem = noisy_circuit.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
        coords = get_detector_coordinates(noisy_circuit)
        self.graph = deduplicate_decoder_graph(build_decoder_graph(dem, coords))
        self.gt = _precompute_graph_tensors(self.graph, prob_feature)
        self.device = torch.device(device)
        self.cfg = dict(hidden_dim=hidden_dim, num_layers=num_layers, heads=heads, dropout=dropout)
        self.model = GNNDecoder(**self.cfg).to(self.device)

    def clone(self) -> "HardwareGNN":
        return copy.deepcopy(self)

    def state(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def load_state(self, st: dict) -> None:
        self.model.load_state_dict(st)

    def logits(self, dets: np.ndarray, batch_size: int = 512) -> np.ndarray:
        self.model.eval()
        out = []
        with torch.no_grad():
            for a in range(0, len(dets), batch_size):
                b = make_graph_batch(self.gt, dets[a:a + batch_size], self.device)
                out.append(self.model(b).float().squeeze(1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def predict(self, dets: np.ndarray, batch_size: int = 512) -> np.ndarray:
        return self.logits(dets, batch_size) > 0

    def ler(self, dets: np.ndarray, obs: np.ndarray, batch_size: int = 512) -> float:
        return float(np.mean(self.predict(dets, batch_size) != obs))

    def train(self, batches: Iterator, n_steps: int, lr: float, val=None, eval_every: Optional[int] = None,
              weight_decay: float = 0.0, log=print, tag: str = "") -> dict:
        """Adam + cosine decay over n_steps; batches yields (dets, obs) numpy arrays. Keeps the weights
        with the lowest LER on val=(dets, obs) (checked every eval_every steps and at the end).
        Returns {"best_val": ..., "history": [(step, loss, val_ler), ...]}."""
        import time
        t0 = time.time()
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + math.cos(math.pi * min(k, n_steps) / n_steps)))
        eval_every = eval_every or max(1, n_steps // 10)
        best, best_state, hist, run = float("inf"), self.state(), [], []
        if val is not None:
            best = self.ler(*val)
            hist.append((0, float("nan"), best))
        for step in range(1, n_steps + 1):
            self.model.train()
            dets, obs = next(batches)
            b = make_graph_batch(self.gt, dets, self.device)
            y = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            loss = F.binary_cross_entropy_with_logits(self.model(b).squeeze(1), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step(); sched.step()
            run.append(loss.item())
            if step % eval_every == 0 or step == n_steps:
                v = self.ler(*val) if val is not None else float("nan")
                hist.append((step, float(np.mean(run)), v))
                el = time.time() - t0
                log(f"    {tag} step {step}/{n_steps}  loss {np.mean(run):.4f}  val LER {v:.4f}  "
                    f"[{el / 60:.1f} min, ~{el / step * (n_steps - step) / 60:.0f} min left]")
                run = []
                if val is not None and v < best:
                    best, best_state = v, self.state()
        if val is not None:
            self.load_state(best_state)
        return {"best_val": best, "history": hist}


def sim_batches(stream: CircuitStream, batch_size: int, refresh_every: int = 0) -> Iterator:
    k = 0
    while True:
        if refresh_every and k and k % refresh_every == 0:
            stream.refresh()
        yield stream.sample(batch_size)
        k += 1


def mixed_batches(real_dets: np.ndarray, real_obs: np.ndarray, stream: CircuitStream, batch_size: int,
                  real_frac: float = 0.5, seed: int = 0) -> Iterator:
    """Each batch: real_frac real shots (drawn without replacement, reshuffled every pass) + simulated rest."""
    rng = np.random.default_rng(seed)
    n_real = max(1, int(round(batch_size * real_frac)))
    order, pos = rng.permutation(len(real_obs)), 0
    while True:
        if pos + n_real > len(order):
            order, pos = rng.permutation(len(real_obs)), 0
        idx = order[pos:pos + n_real]; pos += n_real
        if batch_size - n_real > 0:
            sd, so = stream.sample(batch_size - n_real)
            yield np.concatenate([real_dets[idx], sd]), np.concatenate([real_obs[idx], so])
        else:
            yield real_dets[idx], real_obs[idx]
