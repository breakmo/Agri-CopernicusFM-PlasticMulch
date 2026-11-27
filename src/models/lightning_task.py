"""Base Class."""

from lightning import LightningModule
import torch
import pdb

class LightningTask(LightningModule):
    def __init__(self, args, model_config, data_config):
        super().__init__()
        self.model_config = model_config  # model_config
        self.args = args  # args for optimization params
        self.data_config = data_config  # dataset_config
        self.save_hyperparameters()

    def loss(self, outputs, labels):
        raise NotImplementedError(
            "This method should be implemented in task-specific classes"
        )

    def freeze(self, module):
        for param in module.parameters():
            param.requires_grad = False

    def unfreeze(self, module):
        for param in module.parameters():
            param.requires_grad = True

    def _needs_meta(self) -> bool:
        return getattr(self.model_config, "model_type", None) in {
            "copernicusfm",
            "agri_copernicusfm",
        }
    
    def freeze_non_lora_params(self, module):
        """
        Freeze the encoder parameters except for LoRA-specific ones.
        """
        for name, param in module.named_parameters():
            if "lora" not in name:  # Skip LoRA parameters
                param.requires_grad = False

    def log_metrics(self, outputs, targets, prefix="train"):
        """Abstract method for logging task-specific metrics."""
        raise NotImplementedError(
            "This method should be implemented in task-specific classes"
        )

    def forward(self, samples):
        raise NotImplementedError(
            "This method should be implemented in task-specific classes"
        )

    def training_step(self, batch, batch_idx):
        # current_lr = self.optimizers().param_groups[0]['lr']
        if len(batch)==3:
            images, targets, metas = batch
        else:
            images, targets = batch
            metas = torch.full((images.shape[0], 4), float('nan'))
        #pdb.set_trace()
        if self.model_config.task != "regression":
            targets = targets.long()
        if self._needs_meta():
            outputs = self(images, metas)
        else:
            outputs = self(images)
        loss = self.loss(outputs, targets)
        self.log_metrics(outputs, targets, prefix="train")
        return loss

    def validation_step(self, batch, batch_idx):
        #print("In validation_step, model.training =", self.training)
        #self.training = False
        #pdb.set_trace()
        if len(batch)==3:
            images, targets, metas = batch
        else:
            images, targets = batch
            metas = torch.full((images.shape[0], 4), float('nan'))

        if self.model_config.task != "regression":
            targets = targets.long()
        if self._needs_meta():
            outputs = self(images,metas)
        else:
            outputs = self(images)
        loss = self.loss(outputs, targets)
        self.log_metrics(outputs, targets, prefix="val")
        return loss

    def test_step(self, batch, batch_idx):
        #print("In test_step, model.training =", self.training)
        #self.training = False
        if len(batch)==3:
            images, targets, metas = batch
        else:
            images, targets = batch
            metas = torch.full((images.shape[0], 4), float('nan'))
        if self.model_config.task != "regression":
            targets = targets.long()
        if self._needs_meta():
            outputs = self(images,metas)
        else:
            outputs = self(images)
        loss = self.loss(outputs, targets)
        self.log_metrics(outputs, targets, prefix="test")
        return loss

    def configure_optimizers(self):
        if self.model_config.task == "classification":
            optimizer = torch.optim.SGD(
                self.params_to_optimize(),
                lr=self.args.lr,
                weight_decay=self.args.weight_decay,
            )
        else:
            optimizer = torch.optim.AdamW(self.params_to_optimize(), lr=self.args.lr)

        accumulate_grad_batches = getattr(self.trainer, "accumulate_grad_batches", 1) if hasattr(self, "trainer") and self.trainer else 1
        num_gpus = max(1, getattr(self.args, "num_gpus", 1))
        steps_per_epoch = len(self.trainer.datamodule.train_dataloader()) // max(1, accumulate_grad_batches)
        num_warmup_steps = (steps_per_epoch * self.args.warmup_epochs) // num_gpus
        total_steps = (steps_per_epoch * self.args.epochs) // num_gpus
        total_steps = max(1, total_steps)
        pct_start = float(num_warmup_steps) / float(total_steps) if total_steps > 0 else 0.1
        pct_start = min(0.5, max(0.01, pct_start))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.args.lr,
            total_steps=total_steps,
            anneal_strategy="cos",  # Cosine annealing
            pct_start=pct_start,  # Percentage of warmup
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        # 防御性兼容: 当恢复断点时，若检查点中保存的调度器 total_steps 小于当前设定的总步数
        # (例如原断点来自历史快速测试或调试运行)，同步调整 total_steps，防止 OneCycleLR 在后续步数抛出越界异常
        if "lr_schedulers" in checkpoint and hasattr(self, "trainer") and self.trainer and hasattr(self.trainer, "datamodule"):
            try:
                accumulate_grad_batches = getattr(self.trainer, "accumulate_grad_batches", 1)
                num_gpus = max(1, getattr(self.args, "num_gpus", 1))
                steps_per_epoch = len(self.trainer.datamodule.train_dataloader()) // max(1, accumulate_grad_batches)
                target_total_steps = max(1, (steps_per_epoch * self.args.epochs) // num_gpus)
                for sched in checkpoint["lr_schedulers"]:
                    if "total_steps" in sched and sched["total_steps"] < target_total_steps:
                        print(f"⚠️ [CheckPoint兼容] 检测到恢复的调度器 total_steps ({sched['total_steps']}) 小于当前目标总步数 ({target_total_steps})，自动调整以避免越界崩溃！")
                        sched["total_steps"] = target_total_steps
            except Exception as e:
                print(f"⚠️ on_load_checkpoint 调度器检查提示: {e}")

