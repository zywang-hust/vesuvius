#!/usr/bin/env python3
"""
探测 SegResNet/SegResNetDS 推理显存开销
"""

import torch
import torch.nn.functional as F
import gc

def get_vram_mb():
    """获取当前显存使用量 (MB)"""
    return torch.cuda.memory_allocated() / 1024 / 1024

def get_vram_peak_mb():
    """获取峰值显存使用量 (MB)"""
    return torch.cuda.max_memory_allocated() / 1024 / 1024

def probe_inference(model_name='segresnetds', input_size=256, max_batch=16, use_amp=True):
    """探测推理显存开销"""
    from monai.networks.nets import SegResNet, SegResNetDS

    print("=" * 60)
    print(f"探测 {model_name.upper()} 推理显存开销")
    print("=" * 60)
    print(f"输入尺寸: {input_size}³")
    print(f"AMP (FP16): {use_amp}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"总显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print("=" * 60)

    # 清理
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    baseline = get_vram_mb()
    print(f"\n基线显存: {baseline:.1f} MB")

    # 构建模型
    print(f"\n构建模型...")
    if model_name == 'segresnet':
        model = SegResNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            init_filters=32,
            dropout_prob=0.2,
        )
    elif model_name == 'segresnetds':
        model = SegResNetDS(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            init_filters=32,
            dsdepth=3,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model = model.cuda().eval()
    model_vram = get_vram_mb() - baseline
    print(f"模型显存: {model_vram:.1f} MB")

    # 测试不同 batch size
    print(f"\n{'Batch':<8} {'输入显存':<12} {'峰值显存':<12} {'状态':<10}")
    print("-" * 50)

    results = []
    for batch_size in range(1, max_batch + 1):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        try:
            # 创建输入
            x = torch.randn(batch_size, 1, input_size, input_size, input_size,
                           device='cuda', dtype=torch.float32)
            input_vram = get_vram_mb() - baseline - model_vram

            # 推理
            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast('cuda'):
                        logits = model(x)
                else:
                    logits = model(x)

                # SegResNetDS 返回 list
                if isinstance(logits, list):
                    logits = logits[0]
                probs = torch.softmax(logits, dim=1)[:, 1]

            peak_vram = get_vram_peak_mb() - baseline
            status = "✅ OK"

            results.append({
                'batch': batch_size,
                'input_mb': input_vram,
                'peak_mb': peak_vram,
                'success': True
            })

            print(f"{batch_size:<8} {input_vram:<12.1f} {peak_vram:<12.1f} {status}")

            del x, logits, probs

        except torch.cuda.OutOfMemoryError:
            status = "❌ OOM"
            results.append({
                'batch': batch_size,
                'input_mb': 0,
                'peak_mb': 0,
                'success': False
            })
            print(f"{batch_size:<8} {'-':<12} {'-':<12} {status}")
            break
        except Exception as e:
            print(f"{batch_size:<8} ERROR: {e}")
            break

    # 汇总
    print("\n" + "=" * 60)
    print("汇总")
    print("=" * 60)

    max_success = max([r['batch'] for r in results if r['success']], default=0)
    print(f"模型显存: {model_vram:.1f} MB ({model_vram/1024:.2f} GB)")
    print(f"最大支持 batch: {max_success}")

    if max_success >= 1:
        single = next(r for r in results if r['batch'] == 1)
        print(f"单样本峰值: {single['peak_mb']:.1f} MB ({single['peak_mb']/1024:.2f} GB)")

    if max_success >= 8:
        tta = next(r for r in results if r['batch'] == 8)
        print(f"TTA (batch=8) 峰值: {tta['peak_mb']:.1f} MB ({tta['peak_mb']/1024:.2f} GB)")

    # 计算 TTA 可行性
    print(f"\n推理建议:")
    if max_success >= 8:
        print(f"  ✅ TTA 8x 翻转增强可用")
    elif max_success >= 4:
        print(f"  ⚠️ TTA 需要分 2 批处理 (4+4)")
    elif max_success >= 2:
        print(f"  ⚠️ TTA 需要分 4 批处理 (2+2+2+2)")
    else:
        print(f"  ❌ 显存不足，只能单样本推理")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="segresnetds", choices=["segresnet", "segresnetds"])
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--max_batch", type=int, default=16)
    parser.add_argument("--no_amp", action="store_true", help="禁用 AMP (FP16)")
    args = parser.parse_args()

    probe_inference(
        model_name=args.model,
        input_size=args.size,
        max_batch=args.max_batch,
        use_amp=not args.no_amp
    )
