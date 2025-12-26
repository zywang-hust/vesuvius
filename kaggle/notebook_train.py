# ============================================================
# Kaggle Notebook 训练代码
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

import sys
sys.path.insert(0, '/kaggle/input/vesuvius-scripts/vesuvius-main/src')

from data.dataset import VesuviusDataModule
from losses.combined import CombinedLoss

# ============================================================
# Cell 2: 配置
# ============================================================
DATA_DIR = "/kaggle/input/vesuvius-1603/npy_160"
MODEL_INPUT_SIZE = 160
BATCH_SIZE = 3
ACCUMULATE = 12
MAX_EPOCHS = 300  # Kaggle延长训练（本地200）
LR = 1e-3
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 15  # 适度增加（本地10）

# SegResNetDS 参数（和本地train.py一致）
INIT_FILTERS = 32
DSDEPTH = 3
DS_WEIGHTS = [1.0, 0.5, 0.25]

RESUME_CKPT = None  # 续训: "/kaggle/input/xxx/ckpt/last.ckpt"

# WandB
WANDB_PROJECT = "vesuvius-challenge"
WANDB_ENTITY = "1278117059-huazhong-university-of-science-and-technology"
WANDB_OFFLINE = False  # True: 离线模式

# ============================================================
# Cell 3: 模型（和本地train.py一致）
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
    """Lightning Module - SegResNetDS with Deep Supervision"""

    def __init__(self, lr=LR, weight_decay=WEIGHT_DECAY, max_epochs=MAX_EPOCHS):
        super().__init__()
        self.save_hyperparameters()

        self.model = SegResNetDS(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            init_filters=INIT_FILTERS,
            dsdepth=DSDEPTH,
        )

        self.loss_fn = CombinedLoss(ignore_index=2)
        self.ds_weights = DS_WEIGHTS

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, labels, _ = batch
        batch_size = images.shape[0]

        outputs = self(images)

        # Deep Supervision: outputs is list[3] at scales [160³, 80³, 40³]
        if isinstance(outputs, list):
            total_loss = 0
            loss_components = {"tversky": 0, "ce": 0}

            for i, logits in enumerate(outputs):
                # Downsample labels to match scale
                if i > 0:
                    scale_factor = 1 / (2 ** i)
                    labels_down = torch.nn.functional.interpolate(
                        labels.float(), scale_factor=scale_factor, mode='nearest'
                    ).long()
                else:
                    labels_down = labels

                loss_dict = self.loss_fn(logits, labels_down, return_dict=True)
                weighted_loss = loss_dict["loss"] * self.ds_weights[i]
                total_loss += weighted_loss

                loss_components["tversky"] += loss_dict["tversky"] * self.ds_weights[i]
                loss_components["ce"] += loss_dict["ce"] * self.ds_weights[i]

            loss_val = total_loss
        else:
            loss_dict = self.loss_fn(outputs, labels, return_dict=True)
            loss_val = loss_dict["loss"]
            loss_components = {"tversky": loss_dict["tversky"], "ce": loss_dict["ce"]}

        self.log("train/loss", loss_val, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log("train/tversky", loss_components["tversky"], on_step=False, on_epoch=True, batch_size=batch_size)
        self.log("train/ce", loss_components["ce"], on_step=False, on_epoch=True, batch_size=batch_size)

        return loss_val

    def validation_step(self, batch, batch_idx):
        images, labels, _ = batch
        batch_size = images.shape[0]

        outputs = self(images)

        # Use full-resolution output for metrics
        if isinstance(outputs, list):
            logits = outputs[0]
        else:
            logits = outputs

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
# Cell 4: 训练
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
run_name = f"kaggle_segresnetds_f{INIT_FILTERS}_balanced_{timestamp}"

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
    "loss": "TverskyLoss(α=0.5,β=0.5) + CE",
    "init_filters": INIT_FILTERS,
    "dsdepth": DSDEPTH,
    "ds_weights": DS_WEIGHTS,
    "norm": "Batch Norm (default)",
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
            patience=30,  # 适度增加（本地20 → 30）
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
print(f"Model:       SegResNetDS")
print(f"Input:       {MODEL_INPUT_SIZE}³")
print(f"Batch:       {BATCH_SIZE} x {ACCUMULATE} = {BATCH_SIZE * ACCUMULATE}")
print(f"LR:          {LR}")
print(f"Loss:        Tversky(0.5,0.5) + CE")
print(f"Init Filters:{INIT_FILTERS}")
print(f"DS Depth:    {DSDEPTH}")
print(f"DS Weights:  {DS_WEIGHTS}")
print(f"Epochs:      {MAX_EPOCHS}")
print(f"Warmup:      {WARMUP_EPOCHS}")
print(f"Patience:    30")
print(f"Train:       {len(dm.train_dataset)}")
print(f"Val:         {len(dm.val_dataset)}")
print(f"{'='*60}\n")

trainer.fit(model, dm, ckpt_path=ckpt)

wandb.finish()
print("\nTraining completed!")
print("Checkpoints: /kaggle/working/ckpt/")
