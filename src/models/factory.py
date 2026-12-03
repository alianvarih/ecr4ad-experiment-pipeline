"""Build identical encoder, conditioning and decoder structures for training and evaluation."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace
import json
import torch
from torch import nn
from networks.vision_transformer import Attention, Block, FeatureJitter, LinearAttention2, bMlp


def build_model(cfg, weights=None):
    name = cfg["backbone"]
    if cfg["enable_ecr"] and cfg.get("film_placement", "both") != "both":
        raise ValueError("The implemented conditioned experiments apply FiLM at both locations.")
    if name == "clip_vit_b16":
        from src.models.clip_encoder import build_clip_encoder
        from src.models.conditioned import ConditionedCLIP as Model

        encoder, width = build_clip_encoder(weights), 768
    elif name == "dinov2reg_vit_small_14":
        from networks.dinov2.models.vision_transformer import vit_small

        if cfg["enable_ecr"]:
            from src.models.conditioned import ConditionedViT as Model
        else:
            from models.dino_uad import ViTill as Model
        encoder = vit_small(
            patch_size=14,
            img_size=518,
            block_chunks=0,
            init_values=1.0,
            num_register_tokens=4,
            interpolate_antialias=True,
            interpolate_offset=0.0,
        )
        if weights is not None:
            encoder.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True), strict=True
            )
        width = 384
    elif name == "conch":
        if cfg["enable_ecr"]:
            from models.conch_conditional_uad import ViTill as Model
        else:
            from models.conch_uad import ViTill as Model
        if weights is not None:
            from conch.open_clip_custom import create_model_from_pretrained

            encoder, _ = create_model_from_pretrained("conch_ViT-B-16", str(weights))
        else:
            from conch.open_clip_custom.coca_model import _build_vision_tower

            spec = (
                Path(__file__).resolve().parents[2]
                / "original_ecr4ad/networks/conch/open_clip_custom/model_configs/conch_ViT-B-16.json"
            )
            arch = json.loads(spec.read_text())
            encoder = SimpleNamespace(
                visual=_build_vision_tower(
                    embed_dim=arch["embed_dim"],
                    vision_cfg=arch["vision_cfg"],
                    embed_dim_caption=arch["embed_dim_caption"],
                )
            )
        width = 768
    else:
        raise ValueError(f"Unsupported backbone {name!r}")
    visual = encoder.visual if name == "conch" else encoder
    visual.requires_grad_(False)
    layers = cfg["target_layers"]
    groups = cfg["fuse_layers"]
    if not layers or layers != sorted(set(layers)) or min(layers) < 0 or max(layers) >= 12:
        raise ValueError(f"Invalid encoder blocks {layers}")
    if not groups or any(not group or min(group) < 0 or max(group) >= len(layers) for group in groups):
        raise ValueError(f"Invalid feature fusion groups {groups} for {layers}")
    mlp = bMlp(width, width * 4, width, drop=cfg["bottleneck_dropout"])
    bottleneck = nn.ModuleList(
        [nn.Sequential(FeatureJitter(scale=20), mlp) if cfg["feature_jitter"] else mlp]
    )
    attention = {"qkv_attn": Attention, "linear_attn": LinearAttention2}[cfg["attn_method"]]
    decoder = nn.ModuleList(
        [
            Block(
                dim=width,
                num_heads=cfg["num_heads"],
                mlp_ratio=4.0,
                qkv_bias=True,
                norm_layer=partial(nn.LayerNorm, eps=1e-8),
                attn=attention,
            )
            for _ in layers
        ]
    )
    model = Model(
        encoder=encoder,
        bottleneck=bottleneck,
        decoder=decoder,
        embed_dim=width,
        target_layers=layers,
        fuse_layer_encoder=groups,
        fuse_layer_decoder=groups,
        mask_neighbor_size=cfg["mask_neighbor_size"],
        remove_class_token=cfg["remove_class_token"],
        bottleneck_fusion=cfg["bottleneck_fusion"],
        encoder_require_grad_layer=[],
    )
    if cfg["enable_ecr"]:
        for location, module in (("bottleneck", model.film_in), ("decoder", model.film_dec)):
            module.requires_grad_(
                cfg.get(f"film_{location}_trainable", cfg.get("film_trainable", False))
            )
    return model
