#!/usr/bin/env python3
"""
探测 MedNeXt-M 最大 batch size (160³ 输入)

测试策略：
1. 从小到大尝试 batch size
2. 每次 forward + backward
3. 记录显存使用
4. 找到 OOM 边界
"""

import gc
import torch
import torch.nn as nn
from monai.networks.nets.mednext import create_mednext

# ==================== 配置 ====================
INPUT_SIZE = 160
MEDNEXT_VARIANT = "M"
MEDNEXT_KERNEL_SIZE = 7
DEEP_SUPERVISION = True
PRECISION = "fp16"  # fp16 或 fp32
# =============================================


def get_gpu_memory():
    """获取当前 GPU 显存使用 (MB)"""
    return torch.cuda.memory_allocated() / 1024 / 1024


def get_gpu_memory_reserved():
    """获取 GPU 显存预留 (MB)"""
    return torch.cuda.memory_reserved() / 1024 / 1024


def clear_memory():
    """清理 GPU 显存"""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def test_batch_size(model, batch_size, input_size, use_fp16=True):
    """测试指定 batch size 是否可行"""
    clear_memory()

    try:
        # 创建输入
        x = torch.randn(batch_size, 1, input_size, input_size, input_size, device='cuda')
        if use_fp16:
            x = x.half()

        # 创建标签
        labels = torch.randint(0, 2, (batch_size, 1, input_size, input_size, input_size), device='cuda').long()

        mem_before = get_gpu_memory()

        # Forward
        model.train()
        with torch.amp.autocast('cuda', enabled=use_fp16):
            outputs = model(x)

            # 计算 loss (简化版)
            if isinstance(outputs, (list, tuple)):
                logits = outputs[0]
            else:
                logits = outputs

            loss = nn.functional.cross_entropy(logits, labels.squeeze(1))

        mem_after_forward = get_gpu_memory()

        # Backward
        loss.backward()

        mem_after_backward = get_gpu_memory()

        # 清理
        del x, labels, outputs, logits, loss
        clear_memory()

        return True, mem_before, mem_after_forward, mem_after_backward

    except torch.cuda.OutOfMemoryError:
        clear_memory()
        return False, 0, 0, 0
    except Exception as e:
        clear_memory()
        print(f"Error: {e}")
        return False, 0, 0, 0


def main():
    print("="*60)
    print(f"MedNeXt-{MEDNEXT_VARIANT} Batch Size Probe")
    print("="*60)
    print(f"Input Size:    {INPUT_SIZE}³")
    print(f"Kernel Size:   {MEDNEXT_KERNEL_SIZE}")
    print(f"Deep Supervision: {DEEP_SUPERVISION}")
    print(f"Precision:     {PRECISION}")
    print("="*60)

    # GPU 信息
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU:           {gpu_name}")
        print(f"Total Memory:  {gpu_total:.1f} GB")
    else:
        print("No GPU available!")
        return

    print("="*60)

    # 创建模型
    print("\nLoading model...")
    model = create_mednext(
        variant=MEDNEXT_VARIANT,
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        kernel_size=MEDNEXT_KERNEL_SIZE,
        deep_supervision=DEEP_SUPERVISION,
    )

    use_fp16 = PRECISION == "fp16"
    if use_fp16:
        model = model.half()
    model = model.cuda()

    # 统计参数
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model params:  {num_params:.2f}M")
    print(f"Model memory:  {get_gpu_memory():.1f} MB")
    print()

    # 测试不同 batch size
    print("Testing batch sizes...")
    print("-"*60)
    print(f"{'Batch':>6} | {'Status':>8} | {'Forward':>10} | {'Backward':>10} | {'Peak':>10}")
    print("-"*60)

    max_working_batch = 0

    for batch_size in [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]:
        success, mem_before, mem_forward, mem_backward = test_batch_size(
            model, batch_size, INPUT_SIZE, use_fp16
        )

        if success:
            max_working_batch = batch_size
            print(f"{batch_size:>6} | {'OK':>8} | {mem_forward:>9.1f}M | {mem_backward:>9.1f}M | {get_gpu_memory_reserved():>9.1f}M")
        else:
            print(f"{batch_size:>6} | {'OOM':>8} | {'---':>10} | {'---':>10} | {'---':>10}")
            break

    print("-"*60)
    print(f"\nMax batch size: {max_working_batch}")
    print(f"Recommended:    {max(1, max_working_batch - 1)} (留 buffer)")

    # 计算推荐的 accumulate
    target_effective = 36  # 目标有效 batch size
    if max_working_batch > 0:
        recommended_batch = max(1, max_working_batch - 1)
        accumulate = (target_effective + recommended_batch - 1) // recommended_batch
        print(f"\n推荐配置:")
        print(f"  BATCH_SIZE = {recommended_batch}")
        print(f"  ACCUMULATE_GRAD_BATCHES = {accumulate}")
        print(f"  Effective batch = {recommended_batch * accumulate}")


if __name__ == "__main__":
    main()
