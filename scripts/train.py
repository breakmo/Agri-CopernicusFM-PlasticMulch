# -*- coding: utf-8 -*-
"""
Clean Hydra training script for Agri-CopernicusFM (One-Stage End-to-End Fine-Tuning).

Example:
    python scripts/train.py \
        dataset.csv_files.train=data/train.csv \
        dataset.csv_files.val=data/val.csv \
        dataset.csv_files.test=data/test.csv \
        model.pretrained_path=weights/agri_copernicusfm_backbone.pth
"""

import os
import sys
import warnings
from pathlib import Path

import hydra
import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig, OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from factory import create_model
from datasets.data_module import BenchmarkDataModule

torch.set_float32_matmul_precision("high")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
OmegaConf.register_new_resolver("env", lambda var, default=None: os.getenv(var, default), replace=True)


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.seed, workers=True)
    os.makedirs(cfg.output_dir, exist_ok=True)
    os.makedirs(os.path.join(cfg.output_dir, "logs"), exist_ok=True)

    data_module = BenchmarkDataModule(
        cfg.dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_mem,
    )
    data_module.setup("fit")

    model = create_model(cfg, cfg.model, cfg.dataset)

    if cfg.get("warm_start_ckpt") and os.path.exists(cfg.warm_start_ckpt):
        ckpt = torch.load(cfg.warm_start_ckpt, map_location="cpu", weights_only=False)
        sd = ckpt.get("state_dict", ckpt)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[WarmStart] Loaded {cfg.warm_start_ckpt}: missing={len(missing)}, unexpected={len(unexpected)}")

    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(cfg.output_dir, "checkpoints"),
        filename=f"{cfg.experiment_name}-{{epoch:02d}}-{{val_rmse:.4f}}",
        monitor="val_rmse",
        mode="min",
        save_top_k=3,
        save_last=True,
    )

    trainer = Trainer(
        fast_dev_run=cfg.get("fast_dev_run", False),
        max_epochs=cfg.epochs,
        accelerator="gpu" if (cfg.num_gpus > 0 and torch.cuda.is_available()) else "cpu",
        devices=cfg.num_gpus if (cfg.num_gpus > 0 and torch.cuda.is_available()) else 1,
        strategy=cfg.strategy,
        precision="16-mixed" if (cfg.use_amp and torch.cuda.is_available()) else 32,
        accumulate_grad_batches=cfg.get("accumulate_grad_batches", 1),
        logger=CSVLogger(save_dir=cfg.output_dir, name="logs"),
        callbacks=[ckpt_cb, LearningRateMonitor(logging_interval="epoch"), TQDMProgressBar(refresh_rate=10)],
        check_val_every_n_epoch=1,
        log_every_n_steps=20,
        default_root_dir=cfg.output_dir,
    )

    trainer.fit(model, datamodule=data_module, ckpt_path=cfg.resume or None)
    if ckpt_cb.best_model_path:
        trainer.test(model, datamodule=data_module, ckpt_path=ckpt_cb.best_model_path)


if __name__ == "__main__":
    main()
