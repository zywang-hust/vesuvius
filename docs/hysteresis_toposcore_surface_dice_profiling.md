# 工作记录：Hysteresis / TopoScore / Surface Dice 等价优化与 Profiling

日期：2026-01-08  
范围：`src/scripts/eval_hysteresis.py`、`src/core/metrics.py`（以及推理侧兼容性排查）

## 1. 背景：为什么 `eval_hysteresis.py` 很慢

在全分辨率（通常 320³）上做评分时，三项指标耗时差异极大：

- **TopoScore（Betti matching）**：通常是 **几十秒/volume**，是绝对瓶颈。
- **Surface Dice（edt）**：通常是 **2–3 秒/volume**。
- **VOI**：通常是 **< 1 秒/volume**。

结论：只要还在 320³ 上算 TopoScore，整体速度主要由 TopoScore 决定。

## 2. 约束：必须“完全等价”

本次优化的硬约束是 **结果完全等价**（逐 bit/逐值相等）：

- Hysteresis 输出 mask：要求 `np.array_equal(old, new) == True`
- TopoScore：要求 `float_old == float_new`
- Surface Dice：要求 `float_old == float_new`

不接受 `np.isclose` 或“近似一致”。

## 3. 改动点（按文件）

### 3.1 `src/scripts/eval_hysteresis.py`

1) **Hysteresis 后处理加速**

- 旧：`ndimage.label(weak) + np.isin(...)`
- 新：`ndimage.binary_propagation(strong, mask=weak)`
- 为确保严格等价，新增关键约束：`strong = strong & weak`
  - 原因：当 `t_high < t_low` 或 `prob` 中出现 NaN/Inf 等极端值时，`strong` 可能不是 `weak` 子集；旧实现会“隐式忽略 weak 外的 strong”，新实现必须显式对齐这一语义。

2) **TopoScore 两次计算合并成一次 batch**

- 旧：Simple 与 Hysteresis 各调用一次 `TopoScore.compute`（两次 betti matching）
- 新：使用 `topometrics.toposcore.bm.compute_matching([predA, predB], [gt, gt])` 一次性返回两份匹配结果，再用 `TopoScore._from_result(...)` 恢复 report。
- 目标：**分数完全等价**，但减少重复开销并利用 betti-matching 内部并行。

### 3.2 `src/core/metrics.py`

**Surface Dice 性能优化（不改数学定义）**

- bbox 计算：从 `np.argwhere(union)`（会产生大临时数组）改成轴投影 `any + flatnonzero`（避免大规模坐标展开）。
- 缓存：将 `lookup_tables` 相关 kernel/table 缓存为模块级常量，避免每次调用重复构建。
- 保证：裁剪范围与原实现一致（`[min-1, max+1]` 的 pad 逻辑保持不变），输出严格相等。

### 3.3 推理侧兼容性补充（checkpoint 参数缺失）

部分 checkpoint 的 `hyper_parameters` 里不包含 `init_filters`，导致按默认值建模会 `load_state_dict` shape mismatch。

已通过“从 `state_dict` 的首层卷积权重 shape 推断 `init_filters`”解决兼容性（不影响结果，仅避免加载失败）。

## 4. 严格等价性验证（做过的检查）

### 4.1 Hysteresis：`label+isin` vs `binary_propagation`

- 在 128³ 上对多组阈值（含 `t_high < t_low`）与异常值（NaN/Inf 注入）进行逐体素对比：
  - 结果：`np.array_equal == True`（全部通过）

### 4.2 TopoScore：seq 两次 compute vs batch compute_matching

- 对相同输入分别计算：
  - `TopoScore.compute(predA, gt)` 和 `TopoScore.compute(predB, gt)`
  - `bm.compute_matching([predA, predB], [gt, gt])`
- 结果：两路输出 `float == float`（逐值相等）

### 4.3 Surface Dice：旧 bbox（argwhere） vs 新 bbox（投影）

- 针对空 mask/局部 mask/稠密 mask 等边界 case 对比
- 结果：浮点返回值严格相等

## 5. Profiling 结论（真实预测）

### 5.1 320³ 全分辨率示例

以 `1004283650`（`outputs/inference_patch/*.tif` + `data/raw/train_labels/*.tif`）为例：

- TopoScore：约 **70s**
- Surface Dice：约 **2.6s**
- VOI：约 **0.45s**

瓶颈非常明确：TopoScore。

### 5.2 128³ 下采样对比（评测阶段）

在真实预测下采样到 128³ 的评测中（3 个 volume 实测）：

- Hysteresis：约 **1.5×** 加速（严格等价）
- TopoScore：约 **~2×** 加速（严格等价）
- Surface Dice：约 **~1.06×** 加速（严格等价）

注意：这些加速只覆盖“评分/后处理”阶段；全流程如果包含推理，推理耗时（尤其 CPU 推理）会掩盖部分收益。

## 6. 复现建议（不引入新脚本）

1) 语法检查：`python -m py_compile src/core/metrics.py src/scripts/eval_hysteresis.py`
2) 小样本评测：在 `src/scripts/eval_hysteresis.py` 的 `# ==================== 配置 ====================` 里将 `NUM_SAMPLES` 调小（例如 3/5）。
3) 需要快速验证“等价 + 性能趋势”时，优先在 128³/160³ 上做 profiling，再决定是否值得在 320³ 上跑（TopoScore 在 320³ 极慢）。

