#!/usr/bin/env python3
"""
scripts/train_all.py

Train the learned decoders (GNN, Transformer) for a given
code distance and noise level.

Usage:
    python scripts/train_all.py --distance 5
    python scripts/train_all.py --distance 5 --decoders gnn transformer
    python scripts/train_all.py --all
"""

import argparse
import yaml
import sys
import os
import json
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.utils.config import load_config, add_profile_arg, apply_overrides

# Console output uses Unicode symbols (arrows, checkmarks). On Windows the
# default console codepage (cp1252) can't encode these, so force UTF-8.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import torch

from src.training.dataset import load_dataset, SyndromeDataset
from src.training.losses import compute_pos_weight
from src.training.protocol import protocol_from_cfg
from src.training.streaming import StimStream, noise_sampler_from_cfg
from src.training.conditioning import PoolConditioner
from src.training.resume import REQUEUE_EXIT_CODE
from src.decoders.gnn_decoder import DualChannelGNNDecoder
from src.decoders.transformer_decoder import DualChannelTransformerDecoder
from src.training.train_gnn import train_gnn, train_transformer


def get_dataset_paths(distance: int, p_train: float, data_dir: str, need_train: bool = True):
    base = os.path.join(data_dir, "raw", f"d{distance}_p{p_train:.4f}")
    train_path = base + "_train.npz"
    val_path   = base + "_val.npz"
    if need_train:   # streamed training (--stream) needs only the validation set
        assert os.path.exists(train_path), f"Training data not found: {train_path}\nRun: python scripts/generate_data.py --distance {distance}"
    assert os.path.exists(val_path),   f"Validation data not found: {val_path}\nRun: python scripts/generate_data.py --distance {distance}"
    return train_path, val_path


def _git_commit() -> str:
    try:
        import subprocess
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def batch_size_for_distance(model_cfg: dict, distance: int) -> int:
    """
    Look up a distance-specific batch size (see batch_size_by_distance in
    base_config.yaml), falling back to the model's plain batch_size if the
    distance has no override. Larger code distances produce bigger graphs
    / longer token sequences, so they need a smaller batch to fit a 4GB GPU.
    """
    by_distance = model_cfg.get("batch_size_by_distance", {})
    return by_distance.get(distance, model_cfg["batch_size"])


def main():
    parser = argparse.ArgumentParser(description="Train QEC decoder architectures")
    parser.add_argument("--distance",  type=int,   default=None)
    parser.add_argument("--p_train",   type=float, default=None)
    parser.add_argument("--decoders",  nargs="+",  default=["gnn", "transformer"],
                        choices=["gnn", "transformer"])
    parser.add_argument("--config",    type=str,   default="configs/base_config.yaml")
    add_profile_arg(parser)
    parser.add_argument("--all",       action="store_true", help="Train for all distances in config")
    parser.add_argument("--device",    type=str,   default=None, help="'cuda' or 'cpu'. Default: auto-detect.")
    parser.add_argument("--epochs",    type=int,   default=None, help="Override max_epochs for GNN and Transformer (for quick dry runs)")
    parser.add_argument("--stream",    action="store_true",
                        help="Train GNN/Transformer on fresh Stim shots each epoch (training.stream in config) "
                             "instead of the stored training file")
    parser.add_argument("--noise",     choices=["fixed", "range"], default=None,
                        help="Stream noise: fixed = p_train only (frozen model); range = p log-uniform over "
                             "training.stream.range_low..range_high x p_train (+ random drift if configured)")
    parser.add_argument("--conditioned", action="store_true",
                        help="Noise-conditioned GNN: streamed training (implies --stream) where every shot is "
                             "decoded with its own noise model's edge probabilities (gnn.conditioning in config); "
                             "log-weight edge feature; default tag 'cond'")
    parser.add_argument("--resume",    action="store_true",
                        help="Continue each model from its <run>_last.pt state if present (batch jobs)")
    parser.add_argument("--max_hours", type=float, default=None,
                        help="Stop cleanly after the epoch crossing this wall-clock budget and exit with code 85 "
                             "(batch requeue; rerun with --resume)")
    parser.add_argument("--set",       nargs="+", default=[], metavar="KEY=VALUE",
                        help="Config overrides, e.g. --set gnn.num_layers=16 gnn.hidden_dim=192")
    parser.add_argument("--tag",       type=str, default="",
                        help="Checkpoint/run tag, e.g. 'range' -> gnn_range_d3_best_z.pt (keeps the frozen model)")
    args = parser.parse_args()

    cfg = load_config(args.config, args.profile)
    if args.set:
        apply_overrides(cfg, args.set)
        print(f"Overrides: {' '.join(args.set)}")
    print(f"Config: {args.config} | profile: {cfg['_profile']}")

    # Seed weight init / dropout / shuffling (experiment.seed); vary it per repeat with
    # --set experiment.seed=<k> training.stream.seed=<k>. Resumed runs restore their saved RNG state.
    seed = int(cfg.get("experiment", {}).get("seed", 42))
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"Seed: {seed}")

    p_train  = args.p_train or cfg["noise"]["p_train"]
    data_dir = cfg["data"]["data_dir"]
    loss_cfg = cfg.get("loss", {"type": "bce", "focal_gamma": 2.0, "class_weighting": "none"})
    hw_cfg   = cfg.get("hardware", {"use_amp": True})
    use_amp  = hw_cfg.get("use_amp", True)

    if args.device:
        device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA requested but not available, falling back to CPU")
            device = "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        print(f"Using device: cuda ({torch.cuda.get_device_name(0)})")
    else:
        print("Using device: cpu")

    distances = cfg["noise"]["code_distances"] if args.all else [args.distance or 5]

    if args.conditioned:
        args.stream = True
        args.tag = args.tag or "cond"
        if args.decoders != ["gnn"]:
            print("  [note] --conditioned applies to the GNN only; training GNN only")
            args.decoders = ["gnn"]
    sfx = f"_{args.tag}" if args.tag else ""   # checkpoint tag, e.g. gnn_range_d3
    stopped_for_time = False
    for distance in distances:
        print(f"\n{'='*65}")
        print(f"TRAINING | d={distance} | p_train={p_train:.4f} | device={device}")
        print(f"{'='*65}")


        stream_cfg = dict(cfg.get("training", {}).get("stream", {}))
        cond_cfg = dict(cfg.get("gnn", {}).get("conditioning", {}))
        if args.conditioned:
            stream_cfg["noise"] = cond_cfg.get("noise", "range")
            for k in ("range_low", "range_high", "drift_types", "drift_prob"):
                if k in cond_cfg:
                    stream_cfg[k] = cond_cfg[k]
        if args.noise:
            stream_cfg["noise"] = args.noise
        use_stream = args.stream or cfg.get("training", {}).get("data_source", "files") == "stream"
        train_path, val_path = get_dataset_paths(distance, p_train, data_dir, need_train=not use_stream)
        val_data   = load_dataset(val_path)
        val_ds     = SyndromeDataset(val_data)
        if use_stream:
            train_ds = StimStream(
                distance=distance,
                noise=noise_sampler_from_cfg(stream_cfg, p_train),
                shots_per_epoch=stream_cfg.get("shots_per_epoch", cfg["data"]["n_train"]),
                pool_size=stream_cfg.get("pool_size", 32),
                mix=stream_cfg.get("mix", 8),
                seed=stream_cfg.get("seed", 0) + distance,
                with_spec=args.conditioned,
            )
        else:
            train_ds = SyndromeDataset(load_dataset(train_path))

        print(f"  Train: {train_ds.summary()}")
        print(f"  Val:   {val_ds.summary()}")

        ckpt_dir = os.path.join(cfg["evaluation"]["results_dir"], "checkpoints", f"d{distance}")
        history_dir = os.path.join(cfg["evaluation"]["results_dir"], "training_history")
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(history_dir, exist_ok=True)

        # ── GNN ─────────────────────────────────────────────────────────────
        if "gnn" in args.decoders:
            gcfg = cfg["gnn"]
            decoder_gnn = DualChannelGNNDecoder(
                distance=distance,
                p_train=p_train,
                hidden_dim=gcfg["hidden_dim"],
                num_layers=gcfg["num_layers"],
                heads=gcfg.get("heads", 4),
                dropout=gcfg["dropout"],
                device=device,
                prob_feature="logw" if args.conditioned else gcfg.get("prob_feature", "raw"),
            )
            conditioner = None
            if args.conditioned:
                conditioner = PoolConditioner(
                    decoder_gnn, train_ds,
                    source=cond_cfg.get("source", "mixed"),
                    calib_shots=cond_cfg.get("calib_shots", [1000, 10000]),
                    n0=cond_cfg.get("n0", 1000),
                    seed=stream_cfg.get("seed", 0) + distance,
                )
                print(f"  Conditioning: source={conditioner.source} calib_shots={conditioner.calib_shots} "
                      f"n0={conditioner.n0:g} | edge feature=logw")
            # Model metadata next to the checkpoints, so loaders rebuild the same model.
            with open(os.path.join(ckpt_dir, f"gnn{sfx}_d{distance}_meta.json"), "w") as f:
                json.dump({"prob_feature": decoder_gnn.prob_feature, "conditioned": bool(args.conditioned),
                           "hidden_dim": gcfg["hidden_dim"], "num_layers": gcfg["num_layers"],
                           "heads": gcfg.get("heads", 4), "dropout": gcfg["dropout"],
                           "overrides": args.set, "git": _git_commit(),
                           "stream": stream_cfg if use_stream else None,
                           "conditioning": cond_cfg if args.conditioned else None,
                           "noise_model": cfg["noise"].get("model", "uniform"), "p_train": p_train}, f, indent=2)
            history = train_gnn(
                decoder=decoder_gnn,
                train_dataset=train_ds,
                val_dataset=val_ds,
                max_epochs=args.epochs or gcfg["max_epochs"],
                batch_size=batch_size_for_distance(gcfg, distance),
                learning_rate=gcfg["learning_rate"],
                patience=gcfg["patience"],
                save_dir=ckpt_dir,
                run_name=f"gnn{sfx}_d{distance}",
                loss_type=loss_cfg.get("type", "bce"),
                focal_gamma=loss_cfg.get("focal_gamma", 2.0),
                class_weighting=loss_cfg.get("class_weighting", "none"),
                grad_accum_steps=gcfg.get("grad_accum_steps", 1),
                use_amp=use_amp,
                protocol=protocol_from_cfg(cfg),
                conditioner=conditioner,
                resume=args.resume,
                max_hours=args.max_hours,
            )
            stopped_for_time |= bool(history.get("stopped_for_time"))
            with open(os.path.join(history_dir, f"gnn{sfx}_d{distance}_history.json"), "w") as f:
                json.dump(history, f, indent=2)
            del decoder_gnn
            if device == "cuda":
                torch.cuda.empty_cache()

        # ── Transformer ──────────────────────────────────────────────────────
        if "transformer" in args.decoders:
            tcfg = cfg["transformer"]
            decoder_tfm = DualChannelTransformerDecoder(
                distance=distance,
                p_train=p_train,
                embed_dim=tcfg["embed_dim"],
                num_heads=tcfg["num_heads"],
                num_layers=tcfg["num_layers"],
                ffn_dim=tcfg["ffn_dim"],
                dropout=tcfg["dropout"],
                pos_encoding=tcfg.get("pos_encoding", "v2"),
                device=device,
            )
            history = train_transformer(
                decoder=decoder_tfm,
                train_dataset=train_ds,
                val_dataset=val_ds,
                max_epochs=args.epochs or tcfg["max_epochs"],
                batch_size=batch_size_for_distance(tcfg, distance),
                learning_rate=tcfg["learning_rate"],
                patience=tcfg["patience"],
                save_dir=ckpt_dir,
                run_name=f"transformer{sfx}_d{distance}",
                loss_type=loss_cfg.get("type", "bce"),
                focal_gamma=loss_cfg.get("focal_gamma", 2.0),
                class_weighting=loss_cfg.get("class_weighting", "none"),
                grad_accum_steps=tcfg.get("grad_accum_steps", 1),
                use_amp=use_amp,
                protocol=protocol_from_cfg(cfg),
                resume=args.resume,
                max_hours=args.max_hours,
            )
            stopped_for_time |= bool(history.get("stopped_for_time"))
            with open(os.path.join(history_dir, f"transformer{sfx}_d{distance}_history.json"), "w") as f:
                json.dump(history, f, indent=2)
            del decoder_tfm
            if device == "cuda":
                torch.cuda.empty_cache()

    if stopped_for_time:
        print(f"\nStopped for the time budget ({args.max_hours} h); state saved. "
              f"Exit code {REQUEUE_EXIT_CODE}: rerun with --resume (a batch scheduler can requeue it automatically).")
        sys.exit(REQUEUE_EXIT_CODE)
    print("\nAll training complete.")


if __name__ == "__main__":
    main()
