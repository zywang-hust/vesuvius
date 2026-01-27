# Topo Loss 相关代码归档

拓扑损失 (Betti Matching Loss) 的完整实验代码，包括损失函数、训练脚本和基准测试。

原始文件已从 `src/` 中移除，此处为唯一副本。

---

## 文件清单

| 文件 | 原始路径 | 说明 |
|------|----------|------|
| `betti_matching_loss.py` | `src/losses/` | Betti 匹配拓扑损失函数，包装 C++ pybind 后端 |
| `train_patch_topo.py` | `src/scripts/` | Patch 级拓扑微调训练脚本（从 baseline ckpt 出发） |
| `benchmark_topoloss_patch.py` | `src/scripts/` | 单卡 topo loss 运行时基准测试 |
| `benchmark_topoloss_patch_ddp_fullres.py` | `src/scripts/` | 8 卡 DDP 全分辨率 topo loss 基准测试 |
| `benchmark_topoloss_patch_ddp_split80.py` | `src/scripts/` | 完整 160³ vs 分块 8×80³ topo loss 性能对比 |
| `compare_topoloss_full_vs_split_80_ddp.py` | `src/scripts/` | 量化完整 vs 分块拓扑损失的数学差异与块间边界对占比 |

---

## 核心设计

### BettiMatchingLoss

通过持久同调 (persistent homology) 比较预测和标签的拓扑结构：

- **匹配对 (matched pairs)**：预测和标签中对应的拓扑特征，损失驱动 birth/death 值对齐
- **未匹配对 (unmatched pairs)**：仅在预测中出现的拓扑特征（多余的环/空洞），损失驱动其消失

```python
BettiMatchingLoss(
    ignore_index=2,
    foreground_label=1,
    use_background=True,          # 同时计算前景/背景场
    lambda_matched=2.0,           # 匹配对权重
    lambda_unmatched_input1=1.0,  # 预测侧未匹配对权重
    downsample=1,                 # 1=全分辨率，2=降采样2x
    max_samples=12,               # 每批最多处理样本数
)
```

### 训练集成

通过 `VesuviusSegmentationModule` 的参数控制：

```python
model = VesuviusSegmentationModule(
    topo_loss_fn=topo_loss_fn,      # BettiMatchingLoss 实例
    topo_weight=1e-2,               # topo loss 权重
    topo_warmup_steps=0,            # 权重预热步数
    topo_every_n_steps=1,           # 每 N 步计算一次
    topo_cross_block_size=None,     # 块边界分析（可选）
)
```

总损失：`L = L_seg + topo_weight × L_topo`

### 训练配置 (train_patch_topo.py)

| 参数 | 值 |
|------|-----|
| 起点 | `epoch_183_dice_0.5794.ckpt` (baseline 最优) |
| 学习率 | 1e-4 (保守) |
| 迭代 | 50 iter/epoch × 10 epoch = 500 step/GPU |
| topo_weight | 1e-2 |
| downsample | 1 (全分辨率) |
| 早停 | 关闭 |

---

## 基准测试结论

基准测试回答了一个关键问题：**全分辨率 160³ topo loss 是否可行？**

- `benchmark_topoloss_patch.py`：单卡下不同 downsample 配置的耗时
- `benchmark_topoloss_patch_ddp_fullres.py`：8 卡 DDP 下的实际额外开销
- `benchmark_topoloss_patch_ddp_split80.py`：分块 80³ 能快多少，但数学上不等价
- `compare_topoloss_full_vs_split_80_ddp.py`：分块导致的块间边界对丢失比例

---

## 依赖

- `betti_matching` (C++ pybind 模块，需要 `Betti-Matching-3D/` 编译安装)
- `topological-metrics-kaggle/` (竞赛指标库)
