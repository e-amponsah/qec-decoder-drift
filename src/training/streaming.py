"""
src/training/streaming.py

On-the-fly Stim training data.

Instead of a fixed file of N training shots, every batch is freshly sampled
from Stim. This removes the storage limit at d = 5 / 7 (1M shots of d = 7 is
~1 GB per basis) and lets every batch come from a DIFFERENT noise model,
which the range-trained and noise-conditioned decoders need.

    stream = StimStream(distance=5, noise=RangeNoise(p_train=1e-3), shots_per_epoch=1_000_000)
    for syn_z, lab_z, syn_x, lab_x in stream.batches(batch_size=128):   # one epoch
        ...

Batches have exactly the layout of a DataLoader over SyndromeDataset
(float32 tensors (B, D), (B, 1), (B, D), (B, 1)), so the training loops are
unchanged. With with_spec=True a fifth element gives the index of each
shot's noise model in stream.pool (for noise-conditioned training).

How mixing works: each epoch draws `pool_size` noise models from the noise
sampler and compiles their circuits. Each chunk of `chunk_batches` batches
is built from `mix` pool members, sampled together and shuffled, so a single
batch already contains several noise models.

Noise samplers (callables rng -> NoiseSpec):
    FixedNoise(p)                        the frozen decoder's training point
    RangeNoise(p_train, low, high, ...)  p log-uniform in [low, high] * p_train,
                                         optionally with random structured drift
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Sequence

import numpy as np
import torch

from src.circuits.noise_model import NoiseSpec, DRIFT_TYPES, make_drift_spec, build_both_bases


# ─── Noise samplers ────────────────────────────────────────────────────────

@dataclass
class FixedNoise:
    p: float

    def __call__(self, rng: np.random.Generator) -> NoiseSpec:
        return NoiseSpec(p=self.p, label=f"fixed p={self.p:g}")


@dataclass
class RangeNoise:
    """
    p = p_train * s, s log-uniform in [low, high]. With probability drift_prob a
    random structured drift type from `drift_types` is applied on top, at a level
    drawn between its identity and its strongest configured level (log-uniform for
    multiplicative parameters, uniform otherwise). Hotspot qubits and correlated
    pairs are random (seeded from rng), so the model cannot memorise positions.
    """
    p_train: float
    low: float = 0.25
    high: float = 4.0
    drift_types: Sequence[str] = ()
    drift_prob: float = 0.0
    levels: dict = field(default_factory=dict)        # drift name -> list of levels (default: registry)

    MULTIPLICATIVE = {"d0_global", "d1_readout", "d2_hotspot", "d3_bias", "d5_intra_run"}

    def __call__(self, rng: np.random.Generator) -> NoiseSpec:
        p = self.p_train * math.exp(rng.uniform(math.log(self.low), math.log(self.high)))
        if not self.drift_types or rng.random() >= self.drift_prob:
            return NoiseSpec(p=p, label=f"range p={p:.3g}")
        name = str(rng.choice(list(self.drift_types)))
        _, _, default_levels, identity = DRIFT_TYPES[name]
        top = max(self.levels.get(name, default_levels))
        if name in self.MULTIPLICATIVE:
            v = math.exp(rng.uniform(math.log(identity), math.log(top)))
        else:
            v = rng.uniform(identity, top)
        extra = {}
        if name == "d2_hotspot":
            extra = {"k": int(rng.integers(1, 3)), "seed": int(rng.integers(1, 2**31))}
        elif name == "d6_correlated":
            extra = {"seed": int(rng.integers(0, 2**31))}
        return make_drift_spec(name, p, self._distance, v, **extra)

    _distance: int = 3   # set by StimStream


def noise_sampler_from_cfg(stream_cfg: dict, p_train: float):
    kind = stream_cfg.get("noise", "fixed")
    if kind == "fixed":
        return FixedNoise(p_train)
    if kind == "range":
        return RangeNoise(p_train, low=stream_cfg.get("range_low", 0.25), high=stream_cfg.get("range_high", 4.0),
                          drift_types=tuple(stream_cfg.get("drift_types", ())),
                          drift_prob=stream_cfg.get("drift_prob", 0.0))
    raise ValueError(f"stream noise must be 'fixed' or 'range', got {kind!r}")


# ─── Stream ────────────────────────────────────────────────────────────────

class StimStream:
    """Fresh Stim shots per batch; one call to batches() is one epoch."""

    def __init__(self, distance: int, noise, shots_per_epoch: int = 1_000_000, pool_size: int = 32,
                 mix: int = 8, chunk_batches: int = 16, seed: int = 0, rounds: Optional[int] = None,
                 with_spec: bool = False):
        self.distance, self.noise, self.shots_per_epoch = distance, noise, int(shots_per_epoch)
        self.pool_size = pool_size if not isinstance(noise, FixedNoise) else 1
        self.mix = min(mix, self.pool_size)
        self.chunk_batches, self.rounds, self.with_spec = chunk_batches, rounds, with_spec
        self.rng = np.random.default_rng(seed)
        self.epoch = 0
        if isinstance(noise, RangeNoise):
            noise._distance = distance
        self.pool: List[NoiseSpec] = []
        self._samplers = []
        self.on_refresh: list = []          # callbacks(stream) after each new pool (e.g. PoolConditioner)
        self.num_detectors = None

    # SyndromeDataset-like metadata, so existing code and logging keep working
    @property
    def p_physical(self):
        return getattr(self.noise, "p", getattr(self.noise, "p_train", float("nan")))

    def summary(self) -> str:
        return (f"StimStream | d={self.distance} | noise={type(self.noise).__name__} | "
                f"{self.shots_per_epoch:,} fresh shots/epoch | pool={self.pool_size} mix={self.mix}")

    def num_batches(self, batch_size: int) -> int:
        return math.ceil(self.shots_per_epoch / batch_size)

    def refresh_pool(self) -> None:
        """Draw this epoch's noise models and compile their samplers."""
        self.pool, self._samplers = [], []
        for _ in range(self.pool_size):
            spec = self.noise(self.rng)
            cz, cx = build_both_bases(self.distance, spec, self.rounds)
            s = int(self.rng.integers(0, 2**62))
            self.pool.append(spec)
            self._samplers.append((cz.compile_detector_sampler(seed=s), cx.compile_detector_sampler(seed=s + 1)))
            self.num_detectors = cz.num_detectors
        for cb in self.on_refresh:
            cb(self)

    def batches(self, batch_size: int) -> Iterator[tuple]:
        """One epoch of batches: (syn_z, lab_z, syn_x, lab_x[, spec_idx])."""
        self.refresh_pool()
        self.epoch += 1
        n_batches = self.num_batches(batch_size)
        done = 0
        while done < n_batches:
            nb = min(self.chunk_batches, n_batches - done)
            n = nb * batch_size
            members = self.rng.choice(len(self.pool), size=self.mix, replace=self.mix > len(self.pool))
            per = np.full(self.mix, n // self.mix)
            per[: n % self.mix] += 1
            parts_z, parts_oz, parts_x, parts_ox, idx = [], [], [], [], []
            for m, k in zip(members, per):
                if k == 0:
                    continue
                sz, sx = self._samplers[m]
                dz, oz = sz.sample(int(k), separate_observables=True)
                dx, ox = sx.sample(int(k), separate_observables=True)
                parts_z.append(dz); parts_oz.append(oz); parts_x.append(dx); parts_ox.append(ox)
                idx.append(np.full(int(k), m))
            perm = self.rng.permutation(n)
            dz = np.concatenate(parts_z)[perm]; oz = np.concatenate(parts_oz)[perm]
            dx = np.concatenate(parts_x)[perm]; ox = np.concatenate(parts_ox)[perm]
            spec_idx = np.concatenate(idx)[perm]
            for b in range(nb):
                sl = slice(b * batch_size, (b + 1) * batch_size)
                out = (torch.from_numpy(dz[sl].astype(np.float32)), torch.from_numpy(oz[sl].astype(np.float32)),
                       torch.from_numpy(dx[sl].astype(np.float32)), torch.from_numpy(ox[sl].astype(np.float32)))
                yield out + ((torch.from_numpy(spec_idx[sl]),) if self.with_spec else ())
            done += nb


class _EpochLoader:
    """Wraps a StimStream so `len(loader)` and `for batch in loader` behave like a DataLoader."""

    def __init__(self, stream: StimStream, batch_size: int):
        self.stream, self.batch_size = stream, batch_size

    def __len__(self):
        return self.stream.num_batches(self.batch_size)

    def __iter__(self):
        return self.stream.batches(self.batch_size)


def make_train_loader(train_dataset, batch_size: int):
    """DataLoader for a SyndromeDataset, or an epoch loader for a StimStream."""
    if isinstance(train_dataset, StimStream):
        return _EpochLoader(train_dataset, batch_size)
    from src.training.dataset import make_dataloader
    return make_dataloader(train_dataset, batch_size=batch_size, shuffle=True)
