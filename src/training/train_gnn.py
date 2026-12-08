"""
src/training/train_gnn.py  (also covers Transformer training)

Supervised training loops for GNN and Transformer decoders.

Both architectures are trained as binary classifiers:
  Loss: Focal loss (or plain pos_weight-scaled BCE) -- see
        src/training/losses.py. A logical error only occurs on roughly
        3 to 4 percent of shots at the baseline physical error rate, so
        plain unweighted BCEWithLogitsLoss lets the model minimize its
        loss by simply always predicting "no logical error". The
        pos_weight is computed automatically from each training set's own
        class balance.
  Applied separately to Z-channel and X-channel predictions.

Training features:
  - Class-imbalance-aware loss (focal loss by default)
  - Early stopping on validation LER
  - Cosine annealing learning rate schedule
  - Gradient clipping (max norm 1.0)
  - Automatic Mixed Precision (torch.amp) on CUDA, to fit training within a
    4GB GPU's VRAM budget
  - Gradient accumulation, to simulate a larger effective batch size than
    what fits in VRAM at once
  - torch.cuda.empty_cache() between epochs and between channels, to keep
    peak VRAM down
  - Checkpoint saving (best model by val LER)
"""

import os
import time
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.data import Batch
from tqdm import tqdm

from src.decoders.gnn_decoder import DualChannelGNNDecoder, dem_to_graph, make_graph_batch
from src.decoders.transformer_decoder import DualChannelTransformerDecoder
from src.training.dataset import SyndromeDataset, make_dataloader
from src.training.streaming import StimStream, make_train_loader
from src.training.losses import build_loss, compute_pos_weight
from src.training.protocol import DEFAULTS as PROTOCOL_DEFAULTS, build_scheduler, build_ema, ema_weights, ChannelSelector
from src.training.resume import last_state_path, save_state, load_state
import math


def _step_optimizer(scaler, optimizer, model, use_amp: bool) -> None:
    """Unscale, clip, step, and reset gradients for one accumulation window."""
    if use_amp:
        scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if use_amp:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad()


# ─── GNN Training ─────────────────────────────────────────────────────────────

def train_gnn(
    decoder: DualChannelGNNDecoder,
    train_dataset: SyndromeDataset,
    val_dataset: SyndromeDataset,
    max_epochs: int = 50,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    patience: int = 7,
    save_dir: str = "results/checkpoints/",
    run_name: str = "gnn",
    loss_type: str = "bce",
    focal_gamma: float = 2.0,
    class_weighting: str = "none",
    grad_accum_steps: int = 1,
    use_amp: bool = True,
    protocol: dict = None,
    conditioner=None,
    resume: bool = False,
    max_hours: float = None,
) -> dict:
    """
    Train the dual-channel GNN decoder.

    Args:
        decoder:          DualChannelGNNDecoder instance.
        train_dataset:    SyndromeDataset for training.
        val_dataset:      SyndromeDataset for validation.
        max_epochs:       Maximum training epochs.
        batch_size:       Mini-batch size (per accumulation step; the
                           effective batch size is batch_size * grad_accum_steps).
        learning_rate:    Initial learning rate.
        patience:         Early stopping patience (epochs without val improvement).
        save_dir:         Directory for checkpoints.
        run_name:         Identifier for this run.
        loss_type:        "focal" or "bce", see src/training/losses.py.
        focal_gamma:      Focusing parameter for focal loss.
        grad_accum_steps: Number of mini-batches to accumulate gradients over
                           before each optimizer step.
        use_amp:          Enable torch.amp mixed precision (only takes
                           effect on a CUDA device; ignored on CPU).
        conditioner:      Optional PoolConditioner (src/training/conditioning.py):
                           each shot is decoded with the edge features of the noise
                           model it came from (noise-conditioned training). Needs a
                           StimStream built with with_spec=True.
        resume:           Continue from <save_dir>/<run_name>_last.pt if it exists
                           (written after every epoch; src/training/resume.py).
        max_hours:        Stop cleanly after the epoch that crosses this wall-clock
                           budget; history["stopped_for_time"] is then True.

    Returns:
        Training history dict with per-epoch losses and val LERs.
    """
    os.makedirs(save_dir, exist_ok=True)
    device = decoder.device
    use_amp = use_amp and device.type == "cuda"

    # Class weighting. "none" (default) trains for the minimum number of wrong
    # calls, which is exactly what logical error rate measures. "balanced"
    # (pos_weight = N_neg / N_pos) shifts the decision point to a flip
    # probability of ~1/(1 + pos_weight) and inflates LER; available for
    # comparison only.
    if class_weighting == "balanced" and isinstance(train_dataset, StimStream):
        raise ValueError("class_weighting='balanced' needs a fixed training set, not a StimStream")
    if class_weighting == "balanced":
        pos_weight_z = compute_pos_weight(train_dataset.observables_z.numpy())
        pos_weight_x = compute_pos_weight(train_dataset.observables_x.numpy())
    elif class_weighting == "none":
        pos_weight_z = pos_weight_x = 1.0
    else:
        raise ValueError(f"class_weighting must be 'none' or 'balanced', got {class_weighting!r}")
    criterion_z = build_loss(loss_type, pos_weight=pos_weight_z, focal_gamma=focal_gamma)
    criterion_x = build_loss(loss_type, pos_weight=pos_weight_x, focal_gamma=focal_gamma)

    optimizer_z = torch.optim.Adam(decoder.gnn_z.parameters(), lr=learning_rate)
    optimizer_x = torch.optim.Adam(decoder.gnn_x.parameters(), lr=learning_rate)
    scaler_z = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_x = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_loader = make_train_loader(train_dataset, batch_size)
    n_batches = len(train_loader)

    # Shared training protocol (src/training/protocol.py): per-step warm-up +
    # cosine schedule, EMA weights, per-channel model selection, min epochs.
    protocol = {**PROTOCOL_DEFAULTS, **(protocol or {})}
    steps_per_epoch = math.ceil(n_batches / grad_accum_steps)
    total_steps = steps_per_epoch * max_epochs
    scheduler_z = build_scheduler(optimizer_z, total_steps, protocol["warmup_steps"], protocol["eta_min_ratio"])
    scheduler_x = build_scheduler(optimizer_x, total_steps, protocol["warmup_steps"], protocol["eta_min_ratio"])
    ema_z = build_ema(decoder.gnn_z, protocol["ema_decay"])
    ema_x = build_ema(decoder.gnn_x, protocol["ema_decay"])
    ema_pairs = [(decoder.gnn_z, ema_z), (decoder.gnn_x, ema_x)]
    selector = ChannelSelector(
        {"z": decoder.gnn_z, "x": decoder.gnn_x},
        {"z": os.path.join(save_dir, f"{run_name}_best_z.pt"), "x": os.path.join(save_dir, f"{run_name}_best_x.pt")},
        patience=patience,
        min_epochs=int(protocol["min_epochs_frac"] * max_epochs),
        per_channel=protocol["per_channel_best"],
    )

    history = {
        "train_loss_z": [], "train_loss_x": [],
        "val_ler_z": [], "val_ler_x": [], "val_ler_combined": [],
    }

    best_val_ler = float("inf")
    patience_counter = 0
    best_epoch = 0

    print(f"\n{'='*60}")
    print(f"Training GNN decoder | {run_name}")
    print(f"  d={decoder.distance} | p_train={decoder.p_train:.4f}")
    print(f"  max_epochs={max_epochs} | batch_size={batch_size} | grad_accum={grad_accum_steps} "
          f"| effective_batch={batch_size * grad_accum_steps} | lr={learning_rate}")
    print(f"  loss={loss_type} (gamma={focal_gamma}) | pos_weight_z={pos_weight_z:.2f} pos_weight_x={pos_weight_x:.2f}")
    print(f"  amp={use_amp} | protocol: warmup={protocol['warmup_steps']} steps, ema={protocol['ema_decay']}, "
          f"per_channel_best={protocol['per_channel_best']}, min_epochs={int(protocol['min_epochs_frac'] * max_epochs)}")
    print(f"{'='*60}")

    state_parts = {"model_z": decoder.gnn_z, "model_x": decoder.gnn_x, "opt_z": optimizer_z, "opt_x": optimizer_x,
             "sched_z": scheduler_z, "sched_x": scheduler_x, "scaler_z": scaler_z, "scaler_x": scaler_x,
             "ema_z": ema_z, "ema_x": ema_x}
    state_path = last_state_path(save_dir, run_name)
    stream = train_dataset if isinstance(train_dataset, StimStream) else None
    start_epoch, t_start = 1, time.time()
    history["stopped_for_time"] = False
    if resume and os.path.exists(state_path):
        last_epoch, saved_history = load_state(state_path, state_parts, selector, stream, conditioner, map_location=device)
        history.update(saved_history)
        history["stopped_for_time"] = False
        start_epoch = last_epoch + 1
        print(f"  Resumed from {state_path} after epoch {last_epoch}")

    for epoch in range(start_epoch, max_epochs + 1):
        decoder.gnn_z.train()
        decoder.gnn_x.train()

        epoch_loss_z = 0.0
        epoch_loss_x = 0.0
        t0 = time.time()
        optimizer_z.zero_grad()
        optimizer_x.zero_grad()

        for i, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch:3d}", leave=False)):
            syn_z, lab_z, syn_x, lab_x = batch[:4]
            feat_z = feat_x = None
            if conditioner is not None:
                feat_z = conditioner.batch_features("z", batch[4])
                feat_x = conditioner.batch_features("x", batch[4])
            is_accum_boundary = ((i + 1) % grad_accum_steps == 0) or (i == n_batches - 1)

            # ── Z channel ──
            batch_z = make_graph_batch(decoder._graph_tensors_z, syn_z, device, edge_feat=feat_z)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits_z = decoder.gnn_z(batch_z)
                loss_z = criterion_z(logits_z, lab_z.to(device)) / grad_accum_steps
            scaler_z.scale(loss_z).backward()
            if is_accum_boundary:
                _step_optimizer(scaler_z, optimizer_z, decoder.gnn_z, use_amp)
                scheduler_z.step()
                if ema_z is not None:
                    ema_z.update_parameters(decoder.gnn_z)

            # ── X channel ──
            batch_x = make_graph_batch(decoder._graph_tensors_x, syn_x, device, edge_feat=feat_x)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits_x = decoder.gnn_x(batch_x)
                loss_x = criterion_x(logits_x, lab_x.to(device)) / grad_accum_steps
            scaler_x.scale(loss_x).backward()
            if is_accum_boundary:
                _step_optimizer(scaler_x, optimizer_x, decoder.gnn_x, use_amp)
                scheduler_x.step()
                if ema_x is not None:
                    ema_x.update_parameters(decoder.gnn_x)

            epoch_loss_z += loss_z.item() * grad_accum_steps
            epoch_loss_x += loss_x.item() * grad_accum_steps

        if device.type == "cuda":
            torch.cuda.empty_cache()

        avg_loss_z = epoch_loss_z / n_batches
        avg_loss_x = epoch_loss_x / n_batches
        history["train_loss_z"].append(avg_loss_z)
        history["train_loss_x"].append(avg_loss_x)

        # Validation. Use the same (distance-scaled) batch_size as training
        # rather than the method's own default, so validation cannot exceed
        # the VRAM budget training was just tuned to fit within.
        with ema_weights(ema_pairs):
          val_result = decoder.evaluate(
            val_dataset.syndromes_z.numpy(),
            val_dataset.observables_z.numpy(),
            val_dataset.syndromes_x.numpy(),
            val_dataset.observables_x.numpy(),
            batch_size=batch_size,
        )
        history["val_ler_z"].append(val_result["ler_z"])
        history["val_ler_x"].append(val_result["ler_x"])
        history["val_ler_combined"].append(val_result["ler_combined"])

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d}/{max_epochs} | "
            f"loss_z={avg_loss_z:.4f} loss_x={avg_loss_x:.4f} | "
            f"val_LER_z={val_result['ler_z']:.4f} "
            f"val_LER_x={val_result['ler_x']:.4f} "
            f"val_LER_comb={val_result['ler_combined']:.4f} | "
            f"{elapsed:.1f}s"
        )

        with ema_weights(ema_pairs):
            selector.update(epoch, {"z": val_result["ler_z"], "x": val_result["ler_x"]}, val_result["ler_combined"])
        save_state(state_path, epoch, state_parts, selector, history, stream, conditioner)
        save_state(state_path, epoch, state_parts, selector, history, stream, None)
        if selector.should_stop(epoch):
            print(f"\nEarly stopping at epoch {epoch}: no channel improved for {patience} epochs")
            break
        if max_hours is not None and epoch < max_epochs and (time.time() - t_start) / 3600 > max_hours:
            history["stopped_for_time"] = True
            print(f"\nTime budget of {max_hours} h used after epoch {epoch}: state saved to {state_path}; "
                  f"rerun with --resume to continue")
            break
        if max_hours is not None and epoch < max_epochs and (time.time() - t_start) / 3600 > max_hours:
            history["stopped_for_time"] = True
            print(f"\nTime budget of {max_hours} h used after epoch {epoch}: state saved to {state_path}; "
                  f"rerun with --resume to continue")
            break

    print(f"\nTraining complete | {selector.summary()}")
    history["best_epoch_z"], history["best_epoch_x"] = selector.best_epoch["z"], selector.best_epoch["x"]
    history["best_val_ler_z"], history["best_val_ler_x"] = selector.best["z"], selector.best["x"]
    return history


# ─── Transformer Training ─────────────────────────────────────────────────────

def train_transformer(
    decoder: DualChannelTransformerDecoder,
    train_dataset: SyndromeDataset,
    val_dataset: SyndromeDataset,
    max_epochs: int = 50,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    patience: int = 7,
    save_dir: str = "results/checkpoints/",
    run_name: str = "transformer",
    loss_type: str = "bce",
    focal_gamma: float = 2.0,
    class_weighting: str = "none",
    grad_accum_steps: int = 1,
    use_amp: bool = True,
    protocol: dict = None,
    resume: bool = False,
    max_hours: float = None,
) -> dict:
    """
    Train the dual-channel Transformer decoder.
    Same structure as GNN training -- both channels trained independently.
    """
    os.makedirs(save_dir, exist_ok=True)
    device = decoder.device
    use_amp = use_amp and device.type == "cuda"

    # Class weighting. "none" (default) trains for the minimum number of wrong
    # calls, which is exactly what logical error rate measures. "balanced"
    # (pos_weight = N_neg / N_pos) shifts the decision point to a flip
    # probability of ~1/(1 + pos_weight) and inflates LER; available for
    # comparison only.
    if class_weighting == "balanced" and isinstance(train_dataset, StimStream):
        raise ValueError("class_weighting='balanced' needs a fixed training set, not a StimStream")
    if class_weighting == "balanced":
        pos_weight_z = compute_pos_weight(train_dataset.observables_z.numpy())
        pos_weight_x = compute_pos_weight(train_dataset.observables_x.numpy())
    elif class_weighting == "none":
        pos_weight_z = pos_weight_x = 1.0
    else:
        raise ValueError(f"class_weighting must be 'none' or 'balanced', got {class_weighting!r}")
    criterion_z = build_loss(loss_type, pos_weight=pos_weight_z, focal_gamma=focal_gamma)
    criterion_x = build_loss(loss_type, pos_weight=pos_weight_x, focal_gamma=focal_gamma)

    optimizer_z = torch.optim.Adam(decoder.transformer_z.parameters(), lr=learning_rate)
    optimizer_x = torch.optim.Adam(decoder.transformer_x.parameters(), lr=learning_rate)
    scaler_z = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_x = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_loader = make_train_loader(train_dataset, batch_size)
    n_batches = len(train_loader)

    # Shared training protocol (src/training/protocol.py): per-step warm-up +
    # cosine schedule, EMA weights, per-channel model selection, min epochs.
    protocol = {**PROTOCOL_DEFAULTS, **(protocol or {})}
    steps_per_epoch = math.ceil(n_batches / grad_accum_steps)
    total_steps = steps_per_epoch * max_epochs
    scheduler_z = build_scheduler(optimizer_z, total_steps, protocol["warmup_steps"], protocol["eta_min_ratio"])
    scheduler_x = build_scheduler(optimizer_x, total_steps, protocol["warmup_steps"], protocol["eta_min_ratio"])
    ema_z = build_ema(decoder.transformer_z, protocol["ema_decay"])
    ema_x = build_ema(decoder.transformer_x, protocol["ema_decay"])
    ema_pairs = [(decoder.transformer_z, ema_z), (decoder.transformer_x, ema_x)]
    selector = ChannelSelector(
        {"z": decoder.transformer_z, "x": decoder.transformer_x},
        {"z": os.path.join(save_dir, f"{run_name}_best_z.pt"), "x": os.path.join(save_dir, f"{run_name}_best_x.pt")},
        patience=patience,
        min_epochs=int(protocol["min_epochs_frac"] * max_epochs),
        per_channel=protocol["per_channel_best"],
    )

    history = {
        "train_loss_z": [], "train_loss_x": [],
        "val_ler_z": [], "val_ler_x": [], "val_ler_combined": [],
    }

    best_val_ler = float("inf")
    patience_counter = 0
    best_epoch = 0

    print(f"\n{'='*60}")
    print(f"Training Transformer decoder | {run_name}")
    print(f"  d={decoder.distance} | p_train={decoder.p_train:.4f}")
    print(f"  max_epochs={max_epochs} | batch_size={batch_size} | grad_accum={grad_accum_steps} "
          f"| effective_batch={batch_size * grad_accum_steps} | lr={learning_rate}")
    print(f"  loss={loss_type} (gamma={focal_gamma}) | pos_weight_z={pos_weight_z:.2f} pos_weight_x={pos_weight_x:.2f}")
    print(f"  amp={use_amp} | protocol: warmup={protocol['warmup_steps']} steps, ema={protocol['ema_decay']}, "
          f"per_channel_best={protocol['per_channel_best']}, min_epochs={int(protocol['min_epochs_frac'] * max_epochs)}")
    print(f"{'='*60}")

    state_parts = {"model_z": decoder.transformer_z, "model_x": decoder.transformer_x, "opt_z": optimizer_z, "opt_x": optimizer_x,
             "sched_z": scheduler_z, "sched_x": scheduler_x, "scaler_z": scaler_z, "scaler_x": scaler_x,
             "ema_z": ema_z, "ema_x": ema_x}
    state_path = last_state_path(save_dir, run_name)
    stream = train_dataset if isinstance(train_dataset, StimStream) else None
    start_epoch, t_start = 1, time.time()
    history["stopped_for_time"] = False
    if resume and os.path.exists(state_path):
        last_epoch, saved_history = load_state(state_path, state_parts, selector, stream, None, map_location=device)
        history.update(saved_history)
        history["stopped_for_time"] = False
        start_epoch = last_epoch + 1
        print(f"  Resumed from {state_path} after epoch {last_epoch}")

    for epoch in range(start_epoch, max_epochs + 1):
        decoder.transformer_z.train()
        decoder.transformer_x.train()

        epoch_loss_z = 0.0
        epoch_loss_x = 0.0
        t0 = time.time()
        optimizer_z.zero_grad()
        optimizer_x.zero_grad()

        for i, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch:3d}", leave=False)):
            syn_z, lab_z, syn_x, lab_x = batch[:4]
            syn_z = syn_z.to(device)
            lab_z = lab_z.to(device)
            syn_x = syn_x.to(device)
            lab_x = lab_x.to(device)
            is_accum_boundary = ((i + 1) % grad_accum_steps == 0) or (i == n_batches - 1)

            # Z channel
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits_z = decoder.transformer_z(syn_z)
                loss_z = criterion_z(logits_z, lab_z) / grad_accum_steps
            scaler_z.scale(loss_z).backward()
            if is_accum_boundary:
                _step_optimizer(scaler_z, optimizer_z, decoder.transformer_z, use_amp)
                scheduler_z.step()
                if ema_z is not None:
                    ema_z.update_parameters(decoder.transformer_z)

            # X channel
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits_x = decoder.transformer_x(syn_x)
                loss_x = criterion_x(logits_x, lab_x) / grad_accum_steps
            scaler_x.scale(loss_x).backward()
            if is_accum_boundary:
                _step_optimizer(scaler_x, optimizer_x, decoder.transformer_x, use_amp)
                scheduler_x.step()
                if ema_x is not None:
                    ema_x.update_parameters(decoder.transformer_x)

            epoch_loss_z += loss_z.item() * grad_accum_steps
            epoch_loss_x += loss_x.item() * grad_accum_steps

        if device.type == "cuda":
            torch.cuda.empty_cache()

        avg_loss_z = epoch_loss_z / n_batches
        avg_loss_x = epoch_loss_x / n_batches
        history["train_loss_z"].append(avg_loss_z)
        history["train_loss_x"].append(avg_loss_x)

        with ema_weights(ema_pairs):
          val_result = decoder.evaluate(
            val_dataset.syndromes_z.numpy(),
            val_dataset.observables_z.numpy(),
            val_dataset.syndromes_x.numpy(),
            val_dataset.observables_x.numpy(),
            batch_size=batch_size,
        )
        history["val_ler_z"].append(val_result["ler_z"])
        history["val_ler_x"].append(val_result["ler_x"])
        history["val_ler_combined"].append(val_result["ler_combined"])

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d}/{max_epochs} | "
            f"loss_z={avg_loss_z:.4f} loss_x={avg_loss_x:.4f} | "
            f"val_LER_z={val_result['ler_z']:.4f} "
            f"val_LER_x={val_result['ler_x']:.4f} "
            f"val_LER_comb={val_result['ler_combined']:.4f} | "
            f"{elapsed:.1f}s"
        )

        with ema_weights(ema_pairs):
            selector.update(epoch, {"z": val_result["ler_z"], "x": val_result["ler_x"]}, val_result["ler_combined"])
        if selector.should_stop(epoch):
            print(f"\nEarly stopping at epoch {epoch}: no channel improved for {patience} epochs")
            break

    print(f"\nTraining complete | {selector.summary()}")
    history["best_epoch_z"], history["best_epoch_x"] = selector.best_epoch["z"], selector.best_epoch["x"]
    history["best_val_ler_z"], history["best_val_ler_x"] = selector.best["z"], selector.best["x"]
    return history
