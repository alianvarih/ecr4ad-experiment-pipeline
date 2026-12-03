"""Frozen OpenAI CLIP ViT-B/16 visual encoder for MNIST E6."""

import hashlib
from pathlib import Path

import torch

from networks.clip.transformer import QuickGELU, VisionTransformer

CLIP_VIT_B16_SHA256 = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"


class CLIPVisualEncoder(VisionTransformer):
    """Reuse the bundled CLIP layers without its attention-map-only forward path."""

    num_register_tokens = 0

    @property
    def blocks(self):
        return self.transformer.resblocks

    def prepare_tokens(self, images):
        patches = self.conv1(images).flatten(2).transpose(1, 2)
        cls = self.class_embedding.view(1, 1, -1).expand(images.shape[0], 1, -1)
        return self.ln_pre(torch.cat((cls, patches), dim=1) + self.positional_embedding)

    def global_condition(self, tokens):
        return self.ln_post(tokens[:, 0]) @ self.proj


def build_clip_encoder(weights=None):
    encoder = CLIPVisualEncoder(
        image_size=224,
        patch_size=16,
        width=768,
        layers=12,
        heads=12,
        mlp_ratio=4,
        output_dim=512,
        patch_dropout=0.0,
        act_layer=QuickGELU,
    )
    if weights is not None:
        path = Path(weights)
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum != CLIP_VIT_B16_SHA256:
            raise ValueError(f"{path.name} does not match the official OpenAI ViT-B/16 checkpoint.")
        original = torch.jit.load(str(path), map_location="cpu")
        visual_state = {
            key.removeprefix("visual."): value
            for key, value in original.state_dict().items()
            if key.startswith("visual.")
        }
        encoder.load_state_dict(visual_state, strict=True)
        del original, visual_state
    return encoder.requires_grad_(False).eval()
