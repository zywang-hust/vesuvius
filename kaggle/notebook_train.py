# ============================================================
# Kaggle Notebook 训练代码 - SwinUNETR + DiceFocalLoss + SSL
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
# 禁用 rich progress bar，避免 Kaggle notebook 渲染问题
os.environ['TERM'] = 'dumb'

import sys
sys.path.insert(0, '/kaggle/input/vesuvius-scripts/vesuvius-main/src')

# ============================================================
# Cell 2: 配置
# ============================================================
DATA_DIR = "/kaggle/input/vesuvius-1603/npy_160"
MODEL_INPUT_SIZE = 160
BATCH_SIZE = 2  # SwinUNETR 显存占用较大
ACCUMULATE = 18  # batch=2, effective=36
MAX_EPOCHS = 300
LR = 1e-4  # SwinUNETR 预训练模型用较低学习率
LR_MIN = 1e-7
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 20
EARLY_STOP_PATIENCE = 40

# SwinUNETR 参数
FEATURE_SIZE = 48  # SSL 预训练权重要求 feature_size=48
USE_SSL_PRETRAINED = True  # 使用预训练权重
USE_CHECKPOINT = False  # 默认配置

# DiceFocalLoss 参数
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.75
LABEL_SMOOTHING = 0.0  # 关闭 label smoothing

RESUME_CKPT = None  # 续训: "/kaggle/input/xxx/ckpt/last.ckpt"

# WandB
WANDB_PROJECT = "vesuvius-challenge"
WANDB_ENTITY = "1278117059-huazhong-university-of-science-and-technology"
WANDB_OFFLINE = False

# ============================================================
# Cell 3: 数据增强 (对齐本地配置)
# ============================================================
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
import monai.transforms as MT


class VesuviusDataset(Dataset):
    """3D CT volume dataset"""

    def __init__(self, image_paths, label_paths):
        self.image_paths = image_paths
        self.label_paths = label_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = np.load(self.image_paths[idx])
        label = np.load(self.label_paths[idx]).astype(np.uint8)
        frag_id = Path(self.image_paths[idx]).stem

        image_t = torch.from_numpy(image.astype(np.float16)).half()
        label_t = torch.from_numpy(label).to(torch.uint8)

        return image_t, label_t, frag_id


def custom_collate(batch):
    return batch


def split_sequential(data_dir, val_ratio=0.2):
    data_dir = Path(data_dir)
    csv_path = data_dir / "train.csv"
    if not csv_path.exists():
        csv_path = data_dir.parent / "raw" / "train.csv"

    df = pd.read_csv(csv_path)

    all_images, all_labels = [], []
    for _, row in df.iterrows():
        vol_id = row["id"]
        img_path = str(data_dir / "images" / f"{vol_id}.npy")
        lbl_path = str(data_dir / "labels" / f"{vol_id}.npy")

        if os.path.exists(img_path):
            all_images.append(img_path)
            all_labels.append(lbl_path)

    train_size = int(len(all_images) * (1 - val_ratio))
    print(f"Sequential split: Train={train_size}, Val={len(all_images) - train_size}")
    return (all_images[:train_size], all_labels[:train_size],
            all_images[train_size:], all_labels[train_size:])


class VesuviusDataModule(pl.LightningDataModule):
    """DataModule with GPU augmentation - 对齐本地配置"""

    def __init__(self, data_dir, batch_size=1, num_workers=4, val_ratio=0.2):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_ratio = val_ratio
        self.train_transforms = self._get_train_transforms()
        self.val_transforms = MT.Compose([])

    def _get_train_transforms(self):
        """训练增强 - 对齐本地 dataset.py 配置"""
        return MT.Compose([
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            # [关闭] RandRotate90d
            # MT.RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(1, 2)),
            MT.RandRotated(
                keys=["image", "label"],
                range_x=0.52, range_y=0.52, range_z=0.52,
                prob=0.5, keep_size=True,
                mode=["bilinear", "nearest"],
            ),
            # [关闭] CoarseDropout
            # MT.RandCoarseDropoutd(
            #     keys=["image"], holes=20, spatial_size=(24, 24, 24),
            #     dropout_holes=True, fill_value=0, prob=0.5,
            # ),
            MT.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            MT.RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.01),
        ])

    def setup(self, stage=None):
        train_imgs, train_lbls, val_imgs, val_lbls = split_sequential(
            self.data_dir, val_ratio=self.val_ratio
        )
        self.train_dataset = VesuviusDataset(train_imgs, train_lbls)
        self.val_dataset = VesuviusDataset(val_imgs, val_lbls)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, collate_fn=custom_collate,
            pin_memory=True, persistent_workers=self.num_workers > 0,
            prefetch_factor=4 if self.num_workers > 0 else None, drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, collate_fn=custom_collate,
            pin_memory=True, persistent_workers=self.num_workers > 0,
            prefetch_factor=4 if self.num_workers > 0 else None,
        )

    def on_after_batch_transfer(self, batch, dataloader_idx):
        if not isinstance(batch, list):
            return batch

        device = self.trainer.strategy.root_device
        transforms = self.train_transforms if self.trainer.training else self.val_transforms

        images = torch.stack([x for x, y, fid in batch]).to(device, non_blocking=True)
        labels = torch.stack([y for x, y, fid in batch]).to(device, non_blocking=True)
        frag_ids = [fid for x, y, fid in batch]

        x_list, y_list = [], []
        for i in range(len(frag_ids)):
            data = {"image": images[i], "label": labels[i]}
            data = transforms(data)
            x_list.append(data["image"])
            y_list.append(data["label"])

        return torch.stack(x_list), torch.stack(y_list).long(), frag_ids


# ============================================================
# Cell 4: DiceFocalLoss (with label smoothing support)
# ============================================================
import torch.nn as nn
import torch.nn.functional as F


class DiceFocalLoss(nn.Module):
    """DiceFocalLoss = DiceLoss + FocalLoss (with ignore_index and label_smoothing)"""

    def __init__(
        self,
        ignore_index: int = 2,
        gamma: float = 2.0,
        alpha: float = 0.75,
        lambda_dice: float = 1.0,
        lambda_focal: float = 1.0,
        smooth: float = 1e-5,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.gamma = gamma
        self.alpha = alpha
        self.lambda_dice = lambda_dice
        self.lambda_focal = lambda_focal
        self.smooth = smooth
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets, return_dict=False):
        if targets.dim() == 4:
            targets = targets.unsqueeze(1)

        mask = (targets != self.ignore_index).float()
        probs = F.softmax(logits, dim=1)
        pred_fg = probs[:, 1:2]
        pred_bg = probs[:, 0:1]
        target_fg = (targets == 1).float()
        target_bg = (targets == 0).float()

        # Dice Loss (保持 hard label)
        intersection = (pred_fg * target_fg * mask).sum()
        pred_sum = (pred_fg * mask).sum()
        target_sum = (target_fg * mask).sum()
        dice = (2.0 * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)
        dice_loss = 1.0 - dice

        # Focal Loss (支持 label smoothing)
        eps = 1e-7
        e = self.label_smoothing

        if e > 0:
            soft_target_fg = target_fg * (1 - e) + e / 2
            soft_target_bg = target_bg * (1 - e) + e / 2
            focal_fg = -self.alpha * soft_target_fg * ((1 - pred_fg + eps) ** self.gamma) * torch.log(pred_fg + eps)
            focal_bg = -(1 - self.alpha) * soft_target_bg * ((1 - pred_bg + eps) ** self.gamma) * torch.log(pred_bg + eps)
            focal_loss_raw = (focal_fg + focal_bg) * mask
        else:
            focal_fg = -self.alpha * ((1 - pred_fg + eps) ** self.gamma) * torch.log(pred_fg + eps)
            focal_fg = focal_fg * target_fg * mask
            focal_bg = -(1 - self.alpha) * ((1 - pred_bg + eps) ** self.gamma) * torch.log(pred_bg + eps)
            focal_bg = focal_bg * target_bg * mask
            focal_loss_raw = focal_fg + focal_bg

        num_valid = mask.sum() + eps
        focal_loss = focal_loss_raw.sum() / num_valid

        total_loss = self.lambda_dice * dice_loss + self.lambda_focal * focal_loss

        if return_dict:
            return {"loss": total_loss, "dice": dice_loss, "focal": focal_loss}
        return total_loss


# ============================================================
# Cell 5: 模型 - SwinUNETR with SSL
# ============================================================
from datetime import datetime
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor, TQDMProgressBar
from pytorch_lightning.loggers import WandbLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR
from monai.networks.nets import SwinUNETR


class VesuviusModule(pl.LightningModule):
    """Lightning Module - SwinUNETR with DiceFocalLoss"""

    def __init__(self, lr=LR, weight_decay=WEIGHT_DECAY, max_epochs=MAX_EPOCHS):
        super().__init__()
        self.save_hyperparameters()

        self.model = SwinUNETR(
            in_channels=1,
            out_channels=2,
            feature_size=FEATURE_SIZE,
            use_checkpoint=USE_CHECKPOINT,
        )

        # 加载 SSL 预训练权重
        if USE_SSL_PRETRAINED:
            self._load_ssl_weights()

        self.loss_fn = DiceFocalLoss(
            ignore_index=2,
            gamma=FOCAL_GAMMA,
            alpha=FOCAL_ALPHA,
            label_smoothing=LABEL_SMOOTHING,
        )

    def _load_ssl_weights(self):
        """加载 MONAI 官方 SSL 预训练权重"""
        import requests
        import re
        from io import BytesIO

        # MONAI Model Zoo: Self-supervised pre-trained weights for SwinUNETR
        ssl_url = "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/ssl_pretrained_weights.pth"

        print(f"Loading SSL pretrained weights from MONAI Model Zoo...")
        try:
            # 尝试从本地缓存加载
            cache_path = "/kaggle/working/ssl_pretrained_weights.pth"
            if os.path.exists(cache_path):
                ssl_weights = torch.load(cache_path, map_location="cpu", weights_only=False)
                print("Loaded from cache")
            else:
                # 下载权重
                response = requests.get(ssl_url, timeout=60)
                response.raise_for_status()
                ssl_weights = torch.load(BytesIO(response.content), map_location="cpu", weights_only=False)
                # 缓存到本地
                torch.save(ssl_weights, cache_path)
                print("Downloaded and cached")

            # SSL 权重结构: ssl_weights["model"], key 前缀是 "encoder."
            # SwinUNETR 的 key 前缀是 "swinViT."
            # 还需要修复: layers1.0.0. -> layers1.0.
            ssl_dict = ssl_weights["model"]

            # 转换 key
            converted_dict = {}
            for k, v in ssl_dict.items():
                if k.startswith("encoder.") and isinstance(v, torch.Tensor):
                    new_key = k.replace("encoder.", "swinViT.", 1)
                    # 修复 layer 命名: layersX.0.0. -> layersX.0.
                    new_key = re.sub(r'layers(\d+)\.0\.0\.', r'layers\1.0.', new_key)
                    converted_dict[new_key] = v

            # 只加载匹配的层
            model_dict = self.model.state_dict()
            matched_dict = {k: v for k, v in converted_dict.items()
                          if k in model_dict and v.shape == model_dict[k].shape}
            model_dict.update(matched_dict)
            self.model.load_state_dict(model_dict)
            print(f"Loaded {len(matched_dict)}/{len(model_dict)} layers from SSL weights")
        except Exception as e:
            print(f"Warning: Failed to load SSL weights: {e}")
            print("Training from scratch")

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, labels, _ = batch
        batch_size = images.shape[0]

        logits = self(images)
        loss_dict = self.loss_fn(logits, labels, return_dict=True)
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
            optimizer, T_max=max(1, self.hparams.max_epochs - WARMUP_EPOCHS), eta_min=LR_MIN
        )
        scheduler = SequentialLR(
            optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[WARMUP_EPOCHS]
        )

        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


# ============================================================
# Cell 6: 训练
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
run_name = f"kaggle_swinunetr_ssl_{MODEL_INPUT_SIZE}_{timestamp}"

# WandB Logger
wandb_logger = WandbLogger(
    project=WANDB_PROJECT,
    entity=WANDB_ENTITY,
    name=run_name,
    save_dir="/kaggle/working",
    offline=WANDB_OFFLINE,
)
wandb_logger.experiment.config.update({
    "model": "SwinUNETR",
    "input_size": MODEL_INPUT_SIZE,
    "batch_size": BATCH_SIZE,
    "accumulate": ACCUMULATE,
    "effective_batch": BATCH_SIZE * ACCUMULATE,
    "lr": LR,
    "lr_min": LR_MIN,
    "weight_decay": WEIGHT_DECAY,
    "max_epochs": MAX_EPOCHS,
    "warmup_epochs": WARMUP_EPOCHS,
    "precision": "16-mixed",
    "loss": f"DiceFocalLoss(γ={FOCAL_GAMMA}, α={FOCAL_ALPHA}, ls={LABEL_SMOOTHING})",
    "feature_size": FEATURE_SIZE,
    "use_ssl_pretrained": USE_SSL_PRETRAINED,
    "use_checkpoint": USE_CHECKPOINT,
    "label_smoothing": LABEL_SMOOTHING,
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
        TQDMProgressBar(refresh_rate=10),  # 简单进度条，避免 rich 渲染问题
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
print(f"Kaggle Training - SwinUNETR {MODEL_INPUT_SIZE}³")
print(f"{'='*60}")
print(f"Model:       SwinUNETR (SSL pretrained)")
print(f"Feature:     {FEATURE_SIZE}")
print(f"Input:       {MODEL_INPUT_SIZE}³")
print(f"Batch:       {BATCH_SIZE} x {ACCUMULATE} = {BATCH_SIZE * ACCUMULATE}")
print(f"LR:          {LR} -> {LR_MIN}")
print(f"Loss:        DiceFocalLoss(γ={FOCAL_GAMMA}, α={FOCAL_ALPHA}, ls={LABEL_SMOOTHING})")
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
