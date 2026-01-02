# ============================================================
# Kaggle Notebook 训练代码 - SegResNetDS + DiceFocalLoss
#
# 使用方式:
# 1. Dataset 1: vesuvius-scripts (GitHub 代码)
# 2. Dataset 2: vesuvius-1603 (npy_160预处理数据)
# 3. 复制此代码到 Kaggle Notebook
# ============================================================

# ============================================================
# Cell 1: Setup
# ============================================================
# !pip install monai pytorch-lightning wandb -q

import os
# 显存优化 - 必须在 import torch 之前设置
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import sys
sys.path.insert(0, '/kaggle/input/vesuvius-scripts/vesuvius-main/src')

from data.dataset import VesuviusDataModule

# ============================================================
# Cell 2: 配置
# ============================================================
DATA_DIR = "/kaggle/input/vesuvius-1603/npy_160"
MODEL_INPUT_SIZE = 160
BATCH_SIZE = 3
ACCUMULATE = 12  # batch=3, effective=36
MAX_EPOCHS = 300
LR = 1e-3
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 20  # 延长warmup以稳定Focal Loss初期梯度
EARLY_STOP_PATIENCE = 40  # 延长patience观察新损失函数收敛

# SegResNetDS 参数
INIT_FILTERS = 32
DS_DEPTH = 3  # Deep Supervision 层数
DS_WEIGHTS = [1.0, 0.5, 0.25]  # 各层权重

# DiceFocalLoss 参数
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.75  # 前景权重

RESUME_CKPT = None  # 续训: "/kaggle/input/xxx/ckpt/last.ckpt"

# WandB
WANDB_PROJECT = "vesuvius-challenge"
WANDB_ENTITY = "1278117059-huazhong-university-of-science-and-technology"
WANDB_OFFLINE = False  # True: 离线模式

# ============================================================
# Cell 3: DiceFocalLoss
# ============================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceFocalLoss(nn.Module):
    """DiceFocalLoss = DiceLoss + FocalLoss (with ignore_index support)"""

    def __init__(
        self,
        ignore_index: int = 2,
        gamma: float = 2.0,
        alpha: float = 0.75,
        lambda_dice: float = 1.0,
        lambda_focal: float = 1.0,
        smooth: float = 1e-5,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.gamma = gamma
        self.alpha = alpha
        self.lambda_dice = lambda_dice
        self.lambda_focal = lambda_focal
        self.smooth = smooth

    def forward(self, logits, targets, return_dict=False):
        if targets.dim() == 4:
            targets = targets.unsqueeze(1)

        mask = (targets != self.ignore_index).float()
        probs = F.softmax(logits, dim=1)
        pred_fg = probs[:, 1:2]
        pred_bg = probs[:, 0:1]
        target_fg = (targets == 1).float()
        target_bg = (targets == 0).float()

        # Dice Loss
        intersection = (pred_fg * target_fg * mask).sum()
        pred_sum = (pred_fg * mask).sum()
        target_sum = (target_fg * mask).sum()
        dice = (2.0 * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)
        dice_loss = 1.0 - dice

        # Focal Loss
        eps = 1e-7
        focal_fg = -self.alpha * ((1 - pred_fg + eps) ** self.gamma) * torch.log(pred_fg + eps)
        focal_fg = (focal_fg * target_fg * mask).sum()
        focal_bg = -(1 - self.alpha) * ((1 - pred_bg + eps) ** self.gamma) * torch.log(pred_bg + eps)
        focal_bg = (focal_bg * target_bg * mask).sum()
        num_valid = mask.sum() + eps
        focal_loss = (focal_fg + focal_bg) / num_valid

        total_loss = self.lambda_dice * dice_loss + self.lambda_focal * focal_loss

        if return_dict:
            return {"loss": total_loss, "dice": dice_loss, "focal": focal_loss}
        return total_loss


# ============================================================
# Cell 4: 模型 - SegResNetDS
# ============================================================
import pytorch_lightning as pl
from datetime import datetime
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR
from monai.networks.nets import SegResNetDS


class VesuviusModule(pl.LightningModule):
    """Lightning Module - SegResNetDS with DiceFocalLoss"""

    def __init__(self, lr=LR, weight_decay=WEIGHT_DECAY, max_epochs=MAX_EPOCHS):
        super().__init__()
        self.save_hyperparameters()

        self.model = SegResNetDS(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            init_filters=INIT_FILTERS,
            dsdepth=DS_DEPTH,
        )

        self.loss_fn = DiceFocalLoss(
            ignore_index=2,
            gamma=FOCAL_GAMMA,
            alpha=FOCAL_ALPHA,
        )
        self.ds_weights = DS_WEIGHTS

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, labels, _ = batch
        batch_size = images.shape[0]

        outputs = self(images)

        if isinstance(outputs, list):
            total_loss = 0.0
            total_dice = 0.0
            total_focal = 0.0
            for i, logits in enumerate(outputs):
                if i > 0:
                    scale = 2 ** i
                    labels_scaled = F.interpolate(
                        labels.float().unsqueeze(1) if labels.dim() == 4 else labels.float(),
                        scale_factor=1/scale,
                        mode='nearest'
                    ).long()
                    if labels.dim() == 4:
                        labels_scaled = labels_scaled.squeeze(1)
                else:
                    labels_scaled = labels

                loss_dict = self.loss_fn(logits, labels_scaled, return_dict=True)
                total_loss += self.ds_weights[i] * loss_dict["loss"]
                total_dice += self.ds_weights[i] * loss_dict["dice"]
                total_focal += self.ds_weights[i] * loss_dict["focal"]

            weight_sum = sum(self.ds_weights[:len(outputs)])
            loss_val = total_loss / weight_sum
            dice_val = total_dice / weight_sum
            focal_val = total_focal / weight_sum
        else:
            loss_dict = self.loss_fn(outputs, labels, return_dict=True)
            loss_val = loss_dict["loss"]
            dice_val = loss_dict["dice"]
            focal_val = loss_dict["focal"]

        self.log("train/loss", loss_val, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log("train/dice_loss", dice_val, on_step=False, on_epoch=True, batch_size=batch_size)
        self.log("train/focal_loss", focal_val, on_step=False, on_epoch=True, batch_size=batch_size)

        return loss_val

    def validation_step(self, batch, batch_idx):
        images, labels, _ = batch
        batch_size = images.shape[0]

        logits = self(images)
        if isinstance(logits, list):
            logits = logits[0]

        loss_dict = self.loss_fn(logits, labels, return_dict=True)
        loss_val = loss_dict["loss"]

        preds = torch.softmax(logits, dim=1)[:, 1:2]
        mask = (labels != 2)

        preds_bin = (preds > 0.5).float()
        labels_bin = (labels == 1).float()

        intersection = ((preds_bin * labels_bin * mask.float()).sum())
        union = ((preds_bin + labels_bin) * mask.float()).sum()
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)

        self.log("val/loss", loss_val, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=batch_size)
        self.log("val/dice_score", dice, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=batch_size)

        return {"val_loss": loss_val, "val_dice": dice}

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)

        warmup_scheduler = LambdaLR(
            optimizer, lr_lambda=lambda epoch: min(1.0, (epoch + 1) / WARMUP_EPOCHS)
        )
        cosine_scheduler = CosineAnnealingLR(
            optimizer, T_max=max(1, self.hparams.max_epochs - WARMUP_EPOCHS), eta_min=1e-6
        )
        scheduler = SequentialLR(
            optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[WARMUP_EPOCHS]
        )

        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


# ============================================================
# Cell 5: 训练
# ============================================================
import wandb

# WandB 登录
if not WANDB_OFFLINE:
    from kaggle_secrets import UserSecretsClient
    secrets = UserSecretsClient()
    wandb.login(key=secrets.get_secret("WANDB_API_KEY"))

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
run_name = f"kaggle_segresnetds_dicefocal_{MODEL_INPUT_SIZE}_{timestamp}"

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
    "loss": f"DiceFocalLoss(γ={FOCAL_GAMMA}, α={FOCAL_ALPHA})",
    "init_filters": INIT_FILTERS,
    "ds_depth": DS_DEPTH,
    "ds_weights": DS_WEIGHTS,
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
            patience=EARLY_STOP_PATIENCE,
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
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# 断点续训
ckpt = RESUME_CKPT if (RESUME_CKPT and os.path.exists(RESUME_CKPT)) else None
if ckpt:
    print(f"Resuming from: {ckpt}")
else:
    print("Starting fresh training")

print(f"\n{'='*60}")
print(f"Kaggle Training - SegResNetDS {MODEL_INPUT_SIZE}³")
print(f"{'='*60}")
print(f"Model:       SegResNetDS")
print(f"Filters:     {INIT_FILTERS}")
print(f"DS Depth:    {DS_DEPTH}")
print(f"Input:       {MODEL_INPUT_SIZE}³")
print(f"Batch:       {BATCH_SIZE} x {ACCUMULATE} = {BATCH_SIZE * ACCUMULATE}")
print(f"LR:          {LR}")
print(f"Loss:        DiceFocalLoss(γ={FOCAL_GAMMA}, α={FOCAL_ALPHA})")
print(f"Epochs:      {MAX_EPOCHS}")
print(f"Warmup:      {WARMUP_EPOCHS}")
print(f"Patience:    {EARLY_STOP_PATIENCE}")
print(f"Train:       {len(dm.train_dataset)}")
print(f"Val:         {len(dm.val_dataset)}")
print(f"{'='*60}\n")

trainer.fit(model, dm, ckpt_path=ckpt)

wandb.finish()
print("\nTraining completed!")
print("Checkpoints: /kaggle/working/ckpt/")
