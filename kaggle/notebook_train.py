# ============================================================
# Kaggle Notebook 训练代码
#
# 使用方式:
# 1. Dataset 1: vesuvius-scripts (GitHub 代码)
# 2. Dataset 2: vesuvius-3d-npy256-fp16 (预处理数据)
# 3. 复制此代码到 Kaggle Notebook
# ============================================================

# ============================================================
# Cell 1: Setup
# ============================================================
# !pip install monai pytorch-lightning wandb -q

import sys
sys.path.insert(0, '/kaggle/input/vesuvius-scripts/src')

from data.dataset import VesuviusDataModule
from losses.combined import CombinedLoss

# ============================================================
# Cell 2: 配置
# ============================================================
DATA_DIR = "/kaggle/input/vesuvius-3d-npy256-fp16"
MODEL_INPUT_SIZE = 256
BATCH_SIZE = 1
ACCUMULATE = 4
MAX_EPOCHS = 200
LR = 1e-3
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 10

# Deep Supervision
DS_WEIGHTS = [1.0, 0.5, 0.25]

RESUME_CKPT = None  # 续训: "/kaggle/input/xxx/ckpt/last.ckpt"

# WandB
WANDB_PROJECT = "vesuvius-challenge"
WANDB_ENTITY = "1278117059-huazhong-university-of-science-and-technology"
WANDB_OFFLINE = False  # True: 离线模式

# ============================================================
# Cell 3: 模型
# ============================================================
import os
import torch
import pytorch_lightning as pl
from datetime import datetime
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR
from monai.networks.nets import SegResNetDS


class VesuviusModule(pl.LightningModule):
    def __init__(self, lr=LR, weight_decay=WEIGHT_DECAY, max_epochs=MAX_EPOCHS):
        super().__init__()
        self.save_hyperparameters()

        self.model = SegResNetDS(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            init_filters=32,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
            dsdepth=3,
        )
        self.loss_fn = CombinedLoss(ignore_index=2)
        self.ds_weights = DS_WEIGHTS

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, labels, _ = batch
        batch_size = images.shape[0]

        outputs = self(images)

        # Deep Supervision: 多尺度 loss
        if isinstance(outputs, list):
            ds_weight_sum = float(sum(self.ds_weights))
            if ds_weight_sum <= 0:
                raise ValueError(f"Invalid DS weights: {self.ds_weights} (sum={ds_weight_sum})")

            total_loss = 0
            loss_components = {"tversky": 0, "focal": 0}

            for i, logits in enumerate(outputs):
                if i == 0:
                    target = labels
                else:
                    scale = 2 ** i
                    lbl = labels.float() if labels.dim() == 5 else labels.float().unsqueeze(1)
                    target = torch.nn.functional.interpolate(
                        lbl, scale_factor=1/scale, mode='nearest'
                    ).long()

                loss_dict = self.loss_fn(logits, target, return_dict=True)
                total_loss += self.ds_weights[i] * loss_dict["loss"]
                loss_components["tversky"] += self.ds_weights[i] * loss_dict["tversky"]
                loss_components["focal"] += self.ds_weights[i] * loss_dict["focal"]

            # Normalize so loss scale matches non-DS experiments
            loss_val = total_loss / ds_weight_sum
            loss_components["tversky"] = loss_components["tversky"] / ds_weight_sum
            loss_components["focal"] = loss_components["focal"] / ds_weight_sum
        else:
            loss_dict = self.loss_fn(outputs, labels, return_dict=True)
            loss_val = loss_dict["loss"]
            loss_components = {"tversky": loss_dict["tversky"], "focal": loss_dict["focal"]}

        # 记录
        self.log("train/loss", loss_val, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log("train/tversky", loss_components["tversky"], on_step=False, on_epoch=True, batch_size=batch_size)
        self.log("train/focal", loss_components["focal"], on_step=False, on_epoch=True, batch_size=batch_size)

        return loss_val

    def validation_step(self, batch, batch_idx):
        images, labels, _ = batch
        batch_size = images.shape[0]

        outputs = self(images)
        logits = outputs[0] if isinstance(outputs, list) else outputs

        # Loss
        loss_dict = self.loss_fn(logits, labels, return_dict=True)
        loss_val = loss_dict["loss"]

        # Dice
        preds = torch.softmax(logits, dim=1)[:, 1:2]
        mask = (labels != 2)

        preds_bin = (preds > 0.5).float()
        labels_bin = (labels == 1).float()

        intersection = ((preds_bin * labels_bin * mask.float()).sum())
        union = ((preds_bin + labels_bin) * mask.float()).sum()
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)

        # 记录
        self.log("val/loss", loss_val, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=batch_size)
        self.log("val/dice_score", dice, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=batch_size)
        self.log("val/tversky", loss_dict["tversky"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("val/focal", loss_dict["focal"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)

        return {"val_loss": loss_val, "val_dice": dice}

    def configure_optimizers(self):
        optimizer = AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )

        warmup_scheduler = LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: min(1.0, (epoch + 1) / WARMUP_EPOCHS),
        )
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, self.hparams.max_epochs - WARMUP_EPOCHS),
            eta_min=1e-6,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[WARMUP_EPOCHS],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


# ============================================================
# Cell 4: 训练
# ============================================================
import wandb

# WandB 登录
if not WANDB_OFFLINE:
    from kaggle_secrets import UserSecretsClient
    secrets = UserSecretsClient()
    wandb.login(key="")

# DataModule
dm = VesuviusDataModule(
    data_dir=DATA_DIR,
    batch_size=BATCH_SIZE,
    num_workers=4,
    val_ratio=0.2,
)
dm.setup()

# Model
model = VesuviusModule(
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    max_epochs=MAX_EPOCHS,
)

# Run name
timestamp = datetime.now().strftime("%m%d_%H%M")
run_name = f"segresnetds_256_tversky_focal_{timestamp}"

# WandB Logger
wandb_logger = WandbLogger(
    project=WANDB_PROJECT,
    entity=WANDB_ENTITY,
    name=run_name,
    save_dir="/kaggle/working",
    offline=WANDB_OFFLINE,
)
wandb_logger.experiment.config.update({
    "model": "SegResNetDS",
    "input_size": MODEL_INPUT_SIZE,
    "batch_size": BATCH_SIZE,
    "accumulate": ACCUMULATE,
    "effective_batch": BATCH_SIZE * ACCUMULATE,
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "max_epochs": MAX_EPOCHS,
    "warmup_epochs": WARMUP_EPOCHS,
    "precision": "16-mixed",
    "loss": "TverskyLoss(α=0.3,β=0.7) + FocalLoss(γ=2,α=0.75)",
    "dsdepth": 3,
})

# Trainer
trainer = pl.Trainer(
    max_epochs=MAX_EPOCHS,
    accelerator="gpu",
    devices=1,
    precision="16-mixed",
    accumulate_grad_batches=ACCUMULATE,
    gradient_clip_val=1.0,
    gradient_clip_algorithm="norm",
    callbacks=[
        ModelCheckpoint(
            dirpath="/kaggle/working/ckpt",
            filename="epoch_{epoch:03d}_dice_{val/dice_score:.4f}",
            monitor="val/dice_score",
            mode="max",
            save_top_k=3,
            save_last=True,
            auto_insert_metric_name=False,
        ),
        EarlyStopping(
            monitor="val/dice_score",
            mode="max",
            patience=20,
            min_delta=0.001,
            verbose=True,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ],
    logger=wandb_logger,
    log_every_n_steps=10,
    val_check_interval=1.0,
    benchmark=True,
)

torch.set_float32_matmul_precision('medium')

# 断点续训
ckpt = RESUME_CKPT if (RESUME_CKPT and os.path.exists(RESUME_CKPT)) else None
if ckpt:
    print(f"Resuming from: {ckpt}")
else:
    print("Starting fresh training")

print(f"\n{'='*60}")
print(f"Kaggle Training - SegResNetDS {MODEL_INPUT_SIZE}³")
print(f"{'='*60}")
print(f"Model:       SegResNetDS (dsdepth=3)")
print(f"Input:       {MODEL_INPUT_SIZE}³")
print(f"Batch:       {BATCH_SIZE} x {ACCUMULATE} = {BATCH_SIZE * ACCUMULATE}")
print(f"LR:          {LR}")
print(f"Loss:        TverskyLoss(α=0.3,β=0.7) + FocalLoss(γ=2,α=0.75)")
print(f"Epochs:      {MAX_EPOCHS}")
print(f"Train:       {len(dm.train_dataset)}")
print(f"Val:         {len(dm.val_dataset)}")
print(f"{'='*60}\n")

trainer.fit(model, dm, ckpt_path=ckpt)

wandb.finish()
print("\nTraining completed!")
print("Checkpoints: /kaggle/working/ckpt/")
