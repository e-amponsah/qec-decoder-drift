"""
src/evaluation/checkpoints.py

Load trained decoders from their saved checkpoints for evaluation: frozen MWPM
(built from the training noise), the GNN and the transformer.
"""
import json
import os

from src.decoders.mwpm_decoder import MWPMDecoder
from src.decoders.gnn_decoder import DualChannelGNNDecoder
from src.decoders.transformer_decoder import DualChannelTransformerDecoder


def load_trained_decoders(distance: int, p_train: float, cfg: dict, device: str, tag: str = "") -> dict:
    """Load all trained decoders from saved checkpoints."""
    sfx = f"_{tag}" if tag else ""
    gcfg  = cfg["gnn"]
    tcfg  = cfg["transformer"]
    ckpt_dir = os.path.join(cfg["evaluation"]["results_dir"], "checkpoints", f"d{distance}")

    decoders = {}

    # MWPM — no checkpoint needed, built from training noise params
    decoders["mwpm"] = MWPMDecoder(distance=distance, p_train=p_train)

    # GNN
    gnn_path_z = os.path.join(ckpt_dir, f"gnn{sfx}_d{distance}_best_z.pt")
    gnn_path_x = os.path.join(ckpt_dir, f"gnn{sfx}_d{distance}_best_x.pt")
    if os.path.exists(gnn_path_z) and os.path.exists(gnn_path_x):
        meta_path = os.path.join(ckpt_dir, f"gnn{sfx}_d{distance}_meta.json")
        meta = {}
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        gnn = DualChannelGNNDecoder(
            distance=distance, p_train=p_train,
            hidden_dim=meta.get("hidden_dim", gcfg["hidden_dim"]), num_layers=meta.get("num_layers", gcfg["num_layers"]),
            heads=meta.get("heads", gcfg.get("heads", 4)), dropout=meta.get("dropout", gcfg["dropout"]), device=device,
            prob_feature=meta.get("prob_feature", "raw"),
        )
        gnn.meta = meta
        gnn.load(gnn_path_z, gnn_path_x)
        decoders["gnn"] = gnn
    else:
        print(f"  [warn] GNN checkpoints not found — skipping GNN")

    # Transformer
    tfm_path_z = os.path.join(ckpt_dir, f"transformer{sfx}_d{distance}_best_z.pt")
    tfm_path_x = os.path.join(ckpt_dir, f"transformer{sfx}_d{distance}_best_x.pt")
    if os.path.exists(tfm_path_z) and os.path.exists(tfm_path_x):
        tfm = DualChannelTransformerDecoder(
            distance=distance, p_train=p_train,
            embed_dim=tcfg["embed_dim"], num_heads=tcfg["num_heads"],
            num_layers=tcfg["num_layers"], ffn_dim=tcfg["ffn_dim"],
            dropout=tcfg["dropout"], device=device,
            pos_encoding=tcfg.get("pos_encoding", "v2"),
        )
        tfm.load(tfm_path_z, tfm_path_x)
        decoders["transformer"] = tfm
    else:
        print(f"  [warn] Transformer checkpoints not found — skipping Transformer")

    return decoders
