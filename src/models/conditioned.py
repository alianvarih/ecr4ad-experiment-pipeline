import torch
import torch.nn as nn
import math
from models.film import FiLMCondition


class ConditionedViT(nn.Module):
    """ECR4AD with the assignment's final global condition."""

    condition_width = None

    def __init__(
        self,
        encoder,
        bottleneck,
        decoder,
        target_layers=(2, 3, 4, 5, 6, 7, 8, 9),
        fuse_layer_encoder=((0, 1, 2, 3, 4, 5, 6, 7),),
        fuse_layer_decoder=((0, 1, 2, 3, 4, 5, 6, 7),),
        mask_neighbor_size=0,
        remove_class_token=False,
        bottleneck_fusion=True,
        encoder_require_grad_layer=(),
        embed_dim=768,
    ) -> None:
        super().__init__()

        self.encoder = encoder
        self.bottleneck = bottleneck
        self.decoder = decoder
        self.target_layers = target_layers
        self.fuse_layer_encoder = fuse_layer_encoder
        self.fuse_layer_decoder = fuse_layer_decoder
        self.remove_class_token = remove_class_token
        self.encoder_require_grad_layer = encoder_require_grad_layer

        self.mask_neighbor_size = mask_neighbor_size
        self.bottleneck_fusion = bottleneck_fusion

        if hasattr(self.encoder, "num_reg_tokens"):
            self.encoder.num_register_tokens = self.encoder.num_reg_tokens
        elif not hasattr(self.encoder, "num_register_tokens"):
            self.encoder.num_register_tokens = 0

        self.film_in = FiLMCondition(cond_dim=self.condition_width or embed_dim, feat_dim=embed_dim)
        self.film_dec = nn.ModuleList(
            [
                FiLMCondition(cond_dim=self.condition_width or embed_dim, feat_dim=embed_dim)
                for _ in range(len(self.decoder))
            ]
        )

    def encoder_block(self, block, tokens):
        return block(tokens)

    def global_condition(self, tokens):
        return self.encoder.norm(tokens)[:, 0, :]

    def forward(self, x):
        x = self.encoder.prepare_tokens(x)

        en_list = []

        for i, blk in enumerate(self.encoder.blocks):
            x = self.encoder_block(blk, x)
            if i in self.target_layers:
                en_list.append(x)

        prefix = 1 + self.encoder.num_register_tokens
        patches = en_list[0].shape[1] - prefix
        side = math.isqrt(patches)
        if side * side != patches:
            raise ValueError(f"Expected a square patch grid, got {patches} patches.")

        # prefix token is cls token + reg token
        if self.remove_class_token:
            en_list = [e[:, prefix:] for e in en_list]

        condition = self.global_condition(x)
        if self.bottleneck_fusion:
            x = self.fuse_feature(en_list)

        x = self.film_in(x, condition)
        for blk in self.bottleneck:
            x = blk(x)

        if self.mask_neighbor_size > 0:
            attn_mask = self.generate_mask(side, x.device)
        else:
            attn_mask = None

        de_list = []
        for i, blk in enumerate(self.decoder):
            x = self.film_dec[i](x, condition)
            x = blk(x, attn_mask=attn_mask)
            de_list.append(x)
        de_list = de_list[::-1]

        en = [self.fuse_feature([en_list[idx] for idx in idxs]) for idxs in self.fuse_layer_encoder]
        de = [self.fuse_feature([de_list[idx] for idx in idxs]) for idxs in self.fuse_layer_decoder]

        if not self.remove_class_token:  # prefix tokens have not been removed above
            en = [e[:, prefix:, :] for e in en]
            de = [d[:, prefix:, :] for d in de]

        en = [e.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for e in en]

        de = [d.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for d in de]

        return en, de

    def fuse_feature(self, feat_list):
        return torch.stack(feat_list, dim=1).mean(dim=1)

    def generate_mask(self, feature_size, device="cuda"):
        """
        Return the decoder's binary mask. Zero entries suppress neighboring patches.
        """
        h, w = feature_size, feature_size
        hm, wm = self.mask_neighbor_size, self.mask_neighbor_size
        mask = torch.ones(h, w, h, w, device=device)
        for idx_h1 in range(h):
            for idx_w1 in range(w):
                idx_h2_start = max(idx_h1 - hm // 2, 0)
                idx_h2_end = min(idx_h1 + hm // 2 + 1, h)
                idx_w2_start = max(idx_w1 - wm // 2, 0)
                idx_w2_end = min(idx_w1 + wm // 2 + 1, w)
                mask[idx_h1, idx_w1, idx_h2_start:idx_h2_end, idx_w2_start:idx_w2_end] = 0
        mask = mask.view(h * w, h * w)
        if self.remove_class_token:
            return mask
        prefix = 1 + self.encoder.num_register_tokens
        mask_all = torch.ones(h * w + prefix, h * w + prefix, device=device)
        mask_all[prefix:, prefix:] = mask
        return mask_all


class ConditionedCLIP(ConditionedViT):
    condition_width = 512

    def encoder_block(self, block, tokens):
        encoded, _ = block(tokens.transpose(0, 1))
        return encoded.transpose(0, 1)

    def global_condition(self, tokens):
        return self.encoder.global_condition(tokens)
