"""
Model definitions for Vesuvius Challenge - 3D segmentation models

Supported models:
- UNet: Basic 3D UNet with residual units
- SwinUNETR: Swin Transformer + UNet decoder (supports pretrained weights)
- SegResNet: Lightweight SegResNet
- SegResNetDS: SegResNet with Deep Supervision
- SegResNetDS_DCN: SegResNetDS with Deformable Conv at Decoder L0
- MedNeXt: ConvNeXt-based medical segmentation (2023)
"""

import torch
import torch.nn as nn
from pathlib import Path
from monai.networks.nets import UNet, SwinUNETR, SegResNet, SegResNetDS, MedNeXt
from core.dcn.modules.deform_conv import DeformConvPack

# Pretrained weight paths
PRETRAINED_DIR = Path(__file__).parent.parent / "pretrained"
SWINUNETR_PRETRAINED = PRETRAINED_DIR / "swinunetr_ssl_pretrained.pt"

# Download URL for pretrained weights
SWINUNETR_PRETRAINED_URL = "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/swin_unetr.base_5000ep_f48_lr2e-4_pretrained.pt"


def load_swinunetr_pretrained(model: SwinUNETR, pretrained_path: Path = None) -> SwinUNETR:
    """
    Load pretrained weights into SwinUNETR model.
    
    The pretrained weights are from self-supervised pretraining on 5000+ CT scans.
    Only the encoder (swinViT) weights are loaded; the decoder is randomly initialized.
    
    Args:
        model: SwinUNETR model instance
        pretrained_path: Path to pretrained weights file
        
    Returns:
        Model with pretrained encoder weights loaded
    """
    if pretrained_path is None:
        pretrained_path = SWINUNETR_PRETRAINED
    
    if not pretrained_path.exists():
        print(f"Pretrained weights not found at {pretrained_path}")
        print(f"Download from: {SWINUNETR_PRETRAINED_URL}")
        print("Continuing without pretrained weights...")
        return model
    
    print(f"Loading pretrained weights from {pretrained_path.name}")
    
    # Load pretrained checkpoint (weights_only=False needed for MONAI checkpoints)
    checkpoint = torch.load(pretrained_path, map_location="cpu", weights_only=False)
    
    # Extract state_dict from checkpoint
    if "state_dict" in checkpoint:
        pretrained = checkpoint["state_dict"]
    else:
        pretrained = checkpoint
    
    # Match pretrained weights to model's state dict
    model_dict = model.state_dict()
    
    # Filter pretrained weights to only include matching keys with same shape
    pretrained_matched = {}
    for k, v in pretrained.items():
        if k in model_dict and model_dict[k].shape == v.shape:
            pretrained_matched[k] = v
    
    # Load matched weights
    model_dict.update(pretrained_matched)
    model.load_state_dict(model_dict)
    
    matched = len(pretrained_matched)
    total = len(model_dict)
    encoder_keys = [k for k in pretrained_matched.keys() if "swinViT" in k]
    print(f"  Loaded {matched}/{total} parameters ({100*matched/total:.1f}%)")
    print(f"  Encoder (swinViT): {len(encoder_keys)} layers pretrained")
    
    return model


def build_model(
    name: str = "swinunetr",
    in_channels: int = 1,
    out_channels: int = 2,  # baseline: 2 classes (bg + fg)
    # UNet params
    channels: tuple = (16, 32, 64, 128),
    strides: tuple = (2, 2, 2),
    num_res_units: int = 3,
    dropout: float = 0.0,
    # SwinUNETR params (对齐 baseline)
    feature_size: int = 48,
    drop_rate: float = 0.2,
    attn_drop_rate: float = 0.2,
    dropout_path_rate: float = 0.2,
    use_v2: bool = True,  # baseline 用 v2
    use_checkpoint: bool = False,  # baseline 未明确，默认 False
    pretrained: bool = False,  # baseline 未明确
    # SegResNet params (Baseline model)
    init_filters: int = 16,
    dropout_prob: float = 0.2,
):
    """
    Build segmentation model - 支持 Baseline SegResNet

    Args:
        name: "unet", "swinunetr", or "segresnet"
        in_channels: Input channels (1 for grayscale CT)
        out_channels: Output channels (2 for baseline: bg + fg)

        UNet specific:
            channels: Feature channels at each level
            strides: Downsampling strides
            num_res_units: Residual units per level
            dropout: Dropout rate

        SwinUNETR specific:
            feature_size: 48
            drop_rate: 0.2
            attn_drop_rate: 0.2
            dropout_path_rate: 0.2
            use_v2: True
            use_checkpoint: False (默认)
            pretrained: False (默认)

        SegResNet specific (Baseline):
            init_filters: 16
            dropout_prob: 0.2

    Returns:
        nn.Module
    """
    name = name.lower()

    if name == "unet":
        return UNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=channels,
            strides=strides,
            num_res_units=num_res_units,
            dropout=dropout,
            norm="batch",
        )

    elif name == "swinunetr":
        # 完全对齐 Baseline 配置
        model = SwinUNETR(
            in_channels=in_channels,
            out_channels=out_channels,
            feature_size=feature_size,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            dropout_path_rate=dropout_path_rate,
            use_v2=use_v2,
            use_checkpoint=use_checkpoint,
            spatial_dims=3,
        )

        if pretrained:
            model = load_swinunetr_pretrained(model)

        return model

    elif name == "segresnet":
        # Baseline SegResNet 配置
        return SegResNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            init_filters=init_filters,
            dropout_prob=dropout_prob,
        )

    elif name == "segresnetds":
        # SegResNetDS - SegResNet with Deep Supervision
        return SegResNetDS(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            init_filters=init_filters,
            dsdepth=3,  # 3层 deep supervision
        )

    elif name == "segresnetds_dcn":
        # SegResNetDS with Deformable Conv at Decoder L0
        # 方案 A: 在 Decoder L0 最后一个 block 的 conv2 使用 DeformConvPack
        model = SegResNetDS(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            init_filters=init_filters,
            dsdepth=3,
        )

        # 获取原 conv2 的参数
        orig_conv2 = model.up_layers[0].blocks[0].conv2
        in_ch = orig_conv2.in_channels   # 128
        out_ch = orig_conv2.out_channels  # 128

        # 替换为 DeformConvPack (D3D 实现)
        model.up_layers[0].blocks[0].conv2 = DeformConvPack(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        return model

    elif name == "mednext":
        # MedNeXt - ConvNeXt-based (2023)，使用默认参数
        return MedNeXt(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            init_filters=init_filters,
        )

    else:
        raise ValueError(f"Unknown model: {name}. Choose 'unet', 'swinunetr', 'segresnet', 'segresnetds', 'segresnetds_dcn', or 'mednext'.")


def get_model_info(model: torch.nn.Module) -> dict:
    """Get model information."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "total_params_m": total_params / 1e6,
        "trainable_params_m": trainable_params / 1e6,
    }


if __name__ == "__main__":
    # Test models
    print("Testing model builds...")
    print()
    
    # UNet
    unet = build_model("unet")
    info = get_model_info(unet)
    print(f"UNet: {info['total_params_m']:.1f}M params")
    
    # SwinUNETR with pretrained
    print()
    swin = build_model("swinunetr", pretrained=True, use_checkpoint=True)
    info = get_model_info(swin)
    print(f"SwinUNETR: {info['total_params_m']:.1f}M params")
    
    # Test forward pass
    print()
    print("Testing forward pass...")
    x = torch.randn(1, 1, 96, 96, 96)
    
    unet.eval()
    with torch.no_grad():
        out = unet(x)
        print(f"UNet: {x.shape} -> {out.shape}")
    
    swin.eval()
    with torch.no_grad():
        out = swin(x)
        print(f"SwinUNETR: {x.shape} -> {out.shape}")
    
    print()
    print("All tests passed!")
