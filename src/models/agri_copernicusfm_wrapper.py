"""Agri-CopernicusFM dense plastic mulch regression wrapper."""

from __future__ import annotations

import os
import torch
import torch.nn as nn
from mmseg.models.decode_heads import FCNHead, UPerHead
from mmseg.models.necks import Feature2Pyramid

from util.misc import resize
from losses.masked_weighted_loss import MaskedWeightedMSELoss

from .lightning_task import LightningTask
from .backbone.model_vit import (
    vit_base_patch16,
    vit_large_patch16,
    vit_small_patch16,
)


def _load_checkpoint(module: nn.Module, checkpoint_path: str) -> None:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    # Strip "encoder." prefix if loading from a full downstream checkpoint
    if any(k.startswith("encoder.") for k in state_dict.keys()):
        state_dict = {k[len("encoder."):]: v for k, v in state_dict.items() if k.startswith("encoder.")}

    msg = module.load_state_dict(state_dict, strict=False)
    print(
        f"[Agri-CopernicusFM] Loaded backbone weights from {checkpoint_path} "
        f"(missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)})"
    )


def _resolve_weights_path(filename: str | None, required: bool = False) -> str | None:
    if not filename:
        return None
    if os.path.isabs(filename) and os.path.exists(filename):
        return filename
    weights_dir = os.getenv("MODEL_WEIGHTS_DIR", "./weights")
    candidate = os.path.join(weights_dir, filename)
    if os.path.exists(candidate):
        return candidate
    if os.path.exists(filename):
        return filename
    if required:
        raise FileNotFoundError(
            f"Pretrained backbone checkpoint '{filename}' not found in '{weights_dir}'."
        )
    return None


class AgriCopernicusFMRegression(LightningTask):
    """End-to-end 15-band (S1+S2) + spatiotemporal metadata dense plastic mulch regressor."""

    def __init__(self, args, model_config, data_config):
        super().__init__(args, model_config, data_config)

        if getattr(data_config, "sensor_mix", None) != "s1s2":
            raise ValueError("Agri-CopernicusFM currently supports only S1+S2 (15-band) inputs.")

        constructor = {
            "base": vit_base_patch16,
            "large": vit_large_patch16,
            "small": vit_small_patch16,
        }.get(model_config.model_size)
        if constructor is None:
            raise ValueError(f"Unsupported model_size: {model_config.model_size}")

        intermediate_indices = getattr(model_config, "intermediate_indices", [2, 5, 8, 11])
        self.encoder = constructor(
            num_classes=0,
            return_intermediate=True,
            intermediate_indices=intermediate_indices,
            global_pool=False,
        )

        # Optional backbone pretraining weights (skipped during inference when full fine-tuned weights are loaded)
        pretrained_path = getattr(model_config, "pretrained_path", None)
        ckpt_path = _resolve_weights_path(pretrained_path, required=False)
        if ckpt_path:
            _load_checkpoint(self.encoder, ckpt_path)

        if getattr(model_config, "freeze_backbone", False):
            self.freeze(self.encoder)

        edim = model_config.embed_dim
        self.neck = Feature2Pyramid(embed_dim=edim, rescales=[4, 2, 1, 0.5])
        self.decoder = UPerHead(
            in_channels=[edim] * 4,
            in_index=[0, 1, 2, 3],
            pool_scales=(1, 2, 3, 6),
            channels=512,
            dropout_ratio=0.1,
            num_classes=1,
            norm_cfg=dict(type="BN", requires_grad=True),
            align_corners=False,
        )
        self.aux_head = FCNHead(
            in_channels=edim,
            in_index=2,
            channels=256,
            num_convs=1,
            concat_input=False,
            dropout_ratio=0.1,
            num_classes=1,
            norm_cfg=dict(type="BN", requires_grad=True),
            align_corners=False,
        )
        self.criterion = MaskedWeightedMSELoss(alpha=4.0)

    def loss(self, outputs, labels):
        if labels.shape[1] == 2:
            targets = labels[:, 0:1, :, :]
            masks = labels[:, 1:2, :, :]
        else:
            targets = labels
            masks = None
        return self.criterion(outputs[0], targets, masks) + 0.4 * self.criterion(
            outputs[1], targets, masks
        )

    def forward(self, samples: torch.Tensor, metas: torch.Tensor):
        _, feats = self.encoder(
            samples,
            metas,
            self.data_config.band_wavelengths,
            self.data_config.band_bandwidths,
            None,
            self.data_config.input_mode,
            self.data_config.kernel_size,
        )
        feats = self.neck(feats)
        out = resize(self.decoder(feats), size=samples.shape[2:], mode="bilinear", align_corners=False)
        out = torch.sigmoid(out)
        out_aux = resize(self.aux_head(feats), size=samples.shape[2:], mode="bilinear", align_corners=False)
        out_aux = torch.sigmoid(out_aux)
        return out, out_aux

    def params_to_optimize(self):
        if getattr(self.model_config, "freeze_backbone", False):
            return (
                list(self.neck.parameters())
                + list(self.decoder.parameters())
                + list(self.aux_head.parameters())
            )
        return (
            list(self.encoder.parameters())
            + list(self.neck.parameters())
            + list(self.decoder.parameters())
            + list(self.aux_head.parameters())
        )

    def log_metrics(self, outputs, targets, prefix: str = "train"):
        if targets.shape[1] == 2:
            labels = targets[:, 0:1, :, :]
            masks = targets[:, 1:2, :, :]
        else:
            labels = targets
            masks = None

        pred = outputs[0]
        if masks is not None:
            valid = masks > 0
            mse = torch.mean((pred[valid] - labels[valid]) ** 2) if valid.sum() > 0 else torch.tensor(0.0, device=pred.device)
        else:
            mse = torch.mean((pred - labels) ** 2)

        rmse = torch.sqrt(mse)
        loss = self.loss(outputs, targets)
        self.log(f"{prefix}_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log(f"{prefix}_rmse", rmse, on_step=False, on_epoch=True, prog_bar=True)


def AgriCopernicusFMModel(args, model_config, data_config=None):
    task = getattr(args, "task", getattr(model_config, "task", "regression"))
    if task == "regression":
        return AgriCopernicusFMRegression(args, model_config, data_config)
    raise NotImplementedError(f"Unsupported task type for release package: {task}")
