# Topology Loss (Betti Matching) — 实现、调优与性能记录

> 原 `topo_loss_training.md`、`topo_benchmarks.md`、`topo_betti_matching_fullres.md` 合并整理。

本文档记录在本仓库中集成 **Betti‑Matching‑3D** 做 3D 分割 topo loss 的实现方式、训练用法、基准测试与性能排查结论。

## 0. 快速上手

### 环境

```bash
conda activate ven
```

Betti Matching 模块位于 `topological-metrics-kaggle/external/Betti-Matching-3D/build/betti_matching*.so`。若缺失：

```bash
cd topological-metrics-kaggle && make build-betti
```

### Topology 微调训练

脚本：`src/scripts/train_patch_topo.py`

从 patch checkpoint 出发，添加 topology 正则项：`total_loss = base_loss + TOPO_WEIGHT * topo_loss`

**建议起始配置**（每步 full topo 不卡训练）：

| 参数 | 值 | 说明 |
|------|-----|------|
| `TOPO_DOWNSAMPLE` | 4 | 主要 runtime 控制杆 |
| `TOPO_MAX_SAMPLES` | BATCH_SIZE | 全 batch 计算 |
| `TOPO_EVERY_N_STEPS` | 1 | 每步计算 |
| `TOPO_WEIGHT` | 0.01~0.1 | 先小后大 |

> 如需更强 topo 压力，优先提高 `TOPO_WEIGHT`，其次才将 `TOPO_DOWNSAMPLE` 从 4→2（会显著变慢）。

> 关键约束（Full-Res 场景）：
> - **必须用真实场景**：从真实 patch 数据 + 真实模型输出计算 topo loss。
> - **必须 full‑res 等价**：`downsample=1`（不允许 downsample）。
> - 优化只能做"实现/调度层面"的等价优化：不改变 loss 定义、不删项、不做近似。

---

## 1. 代码位置（实现组成）

### 1.1 C++/pybind matcher（Betti‑Matching‑3D）

- matcher 源码目录（本仓库内的 metrics 目录带入）：
  - `topological-metrics-kaggle/external/Betti-Matching-3D/`
- 编译产物（pybind 模块）：
  - `topological-metrics-kaggle/external/Betti-Matching-3D/build/betti_matching*.so`
- Python 侧加载方式：
  - 优先使用 `topometrics._bm_loader.load_betti_matching()`（见 `src/losses/betti_matching_loss.py` 的 loader）

我们为性能实验增加了几个**不改变数学结果**的环境变量旋钮（只影响并行调度）：
- `BETTI_MATCHING_BATCH_WORKERS=<int>`：控制 batch 内并行计算几个样本（见 `topological-metrics-kaggle/external/Betti-Matching-3D/src/_BettiMatching.cpp`）。
- `BETTI_MATCHING_PARALLEL_DIM1=0/1`：是否启用 dim1 内部的嵌套并行（见 `topological-metrics-kaggle/external/Betti-Matching-3D/src/src_3D/dimension_1.cpp`）。
- `BETTI_MATCHING_DIM1_FORCE_ASYNC=0/1`：是否强制 dim1 的 `std::async` 使用 `std::launch::async`（避免被实现选择为 deferred，仍等价但调度不同）。

### 1.2 PyTorch loss wrapper（可微部分）

- `src/losses/betti_matching_loss.py`
  - 调用 `betti_matching.compute_matching(pred_np_list, target_np_list, ...)` 得到 persistence pair 的坐标。
  - matching 本身不可微；我们将坐标视为常量，在 torch 里用 gather/indexing 计算
    - matched terms：预测的 birth/death 与 target 的 birth/death 对齐的平方差
    - unmatched terms（input1）：预测 birth/death 自身平方差
  - 支持 `ignore_index`（本项目为 `2`）并将 ignore 区域填为常数，避免 topology 被 ignore 噪声污染。

loss 的关键参数（训练语义相关）：
- `use_background=True/False`：决定在背景场或前景场上做 topo 约束。
- `include_input1_unmatched_pairs=True/False`：是否包含预测侧 unmatched pairs（full‑res 时这项通常是计算爆炸的主要来源，但本项目 benchmark 采用 True 以保持等价）。
- `downsample`：**必须为 1** 才是 full‑res 等价（本项目强约束）。
- `max_samples`：每个 rank 内计算 topo 的样本数；真实场景 benchmark 为 `12`（与 per‑GPU batch size 相同）。

### 1.3 Benchmark 脚本（真实场景复现）

核心脚本：
- `src/scripts/benchmark_topoloss_patch_ddp_fullres.py`
  - 8 卡 DDP（`torchrun --nproc_per_node=8`）
  - 每卡 batch size = 12
  - patch size = `160^3`
  - checkpoint = `epoch_183_dice_0.5794.ckpt`
  - topo: `downsample=1`，`max_samples=12`
  - 输出：
    - `no_topo` step 时间
    - `topo` step 时间
    - `added` 增量
    - 每个 rank 的 topo 内部分解：`prepare_numpy / compute_matching / gather_reduce` + unmatched/matched 规模

训练 step 对照脚本（直接测 wall time：no_topo vs topo_full(160³) vs topo_split(8×80³)）：
- `src/scripts/benchmark_topoloss_patch_ddp_split80.py`
  - 同样是 8 卡 DDP、per‑GPU bs=12、full‑res（downsample=1）
  - split 模式下会把 160³ 切成 8 个 80³ block，再计算 topo loss（注意：这不是等价实现，只是 runtime 对照）

对照脚本（用于量化 “full 160³” vs “拆成 8×80³” 的偏差与耗时变化）：
- `src/scripts/compare_topoloss_full_vs_split_80_ddp.py`
  - 在同一批真实 logits/labels 上：
    - 计算 full 160³ topo loss
    - 计算 split 后 8×80³ topo loss（并给出“sum(block loss)”等聚合口径）
  - 输出：
    - loss 差异/比例（term-weighted 与按 block 聚合两种口径）
    - unmatched pair 数量变化/比例
    - `compute_matching` 时间变化/比例



---

## 2. 运行方式（推荐命令）

### 2.1 环境

在 `ven` 环境中运行：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate ven
```

### 2.2 Full‑res 8 卡基准（建议先跑这个）

强烈建议关闭常见 CPU 数值库的多线程，避免 DDP 多进程下“嵌套线程过度订阅”：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
BM_PIN_CPU=1 BM_NUMA_MEM=1 \
torchrun --standalone --nproc_per_node=8 src/scripts/benchmark_topoloss_patch_ddp_fullres.py
```

说明：
- `BM_PIN_CPU=1`：脚本内做 NUMA/CPU 绑核，把 8 个 rank 分到两路 socket（减少跨 NUMA 抢带宽/迁移）。
- `BM_NUMA_MEM=1`：通过 `libnuma` 设置“优先在本地 NUMA node 分配内存”（best‑effort），本机实测能再省 ~0.5–1.0s wall time。
- `BM_PIN_CPU_MODE=paired|all|physical`
  - `paired`：**推荐**。每个 rank 独占一组物理 core，并同时拿到该组 core 的两个超线程（避免“两个 rank 共享同一物理 core 的两个线程”）。
  - `all`：直接按 CPU id 切片分配（可能导致不同 rank 落在同一物理 core 的两个超线程上，通常更差）。
  - `physical`：只用每个 core 的一个线程（本机实测更慢，仅用于验证超线程影响）

---

### 2.3 Full 160³ vs 拆成 8×80³ 的量化对照

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
BM_PIN_CPU=1 BM_NUMA_MEM=1 \
torchrun --standalone --nproc_per_node=8 src/scripts/compare_topoloss_full_vs_split_80_ddp.py
```

可选：
- `SPLIT_BM_BATCH_WORKERS=<int>`：限制 split 场景（8×80³，总输入 96）在 C++ 侧的 batch 并行度；用于避免线程过度订阅、提高吞吐（不改变结果，只改变调度）。

### 2.4 训练 step：full 160³ vs split 8×80³

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
BM_PIN_CPU=1 BM_NUMA_MEM=1 \
SPLIT_BM_BATCH_WORKERS=24 \
torchrun --standalone --nproc_per_node=8 src/scripts/benchmark_topoloss_patch_ddp_split80.py
```

说明：
- `SPLIT_BM_BATCH_WORKERS` 需要调优以避免 split 的 96 个 block 导致线程过度订阅；本机实测 `24` 较好。

## 3. 输出字段解释（你最关心的耗时组成）

`benchmark_topoloss_patch_ddp_fullres.py` 会输出两类信息：

### 3.1 Step time（全局墙钟时间）

```
no_topo : wall=2.75s
topo    : wall=36.65s
added   : wall=+33.90s
```

含义：
- `wall`：DDP 最慢 rank 的 step 时间（最符合真实训练吞吐）。
- `no_topo`：仅 base segmentation loss（Dice+Focal + deep supervision）的 step。
- `topo`：base loss + topo loss（full‑res）的 step。
- `added`：topo loss 带来的额外时间开销。

### 3.2 topo_stats（topo loss 内部耗时分解）

每个 rank 会打印类似：

```
prepare=0.33s match=29.10s gather=0.15s matched_terms=47 unmatched_terms=828094
```

含义：
- `prepare`：torch -> CPU numpy 的准备时间（full‑res 下通常 < 0.5s）。
- `match`：C++ matcher 的 `compute_matching` 时间（**主瓶颈，通常 26–36s/rank**）。
- `gather`：根据坐标在 torch 里做索引并归约的时间（通常 ~0.15s）。
- `unmatched_terms`：input1 unmatched pair 的数量（full‑res 下可达 `0.8M – 2.2M`，这是计算爆炸的根因）。

---

## 4. Full‑res 实测结论（8 卡 × bs=12，不 downsample）

在本机硬件（2×52 核/Socket，208 threads；8×H20 GPU）上的代表性结果（**8×DDP，per‑GPU bs=12，patch=160³，downsample=1**）：

- 不加 topo：`~2.74s/step`
- full‑res topo：`~34.9–40.5s/step`
- topo 带来的增量：`+32.1–37.7s/step`（约 `13×` 变慢）

更细的、可复现实测（wall=max over ranks）：

- **无绑核/无 NUMA（最接近“默认环境”）**
  - `no_topo`：`2.748s/step`
  - `topo_full`：`40.481s/step`（added `+37.733s`）
- **NUMA 绑核 + 本地 NUMA 内存（等价优化，不改 loss）**
  - `no_topo`：`2.743s/step`
  - `topo_full`：`35.653s/step`（added `+32.910s`）
  - 相比默认：**节省 `~4.83s/step`（~11.9%）**
- **NUMA 绑核 + 本地 NUMA 内存 + dim1 强制 async（等价优化，不改 loss）**
  - `no_topo`：`2.756s/step`
  - `topo_full`：`34.865s/step`（added `+32.109s`）
  - 相比“仅绑核/NUMA”：再省 `~0.79s/step`（~2.2%）

并行/调度旋钮的等价对照（同样 full‑res）：
- `BM_PIN_CPU=1 BM_NUMA_MEM=1`（默认 `BM_PIN_CPU_MODE=paired`）：**最稳、提升最大**（本机可到 `~35.7s`）
- `BETTI_MATCHING_DIM1_FORCE_ASYNC=1`：在上述基础上还能再榨 `~2%`（本机到 `~34.9s`）
- `BM_PIN_CPU_MODE=physical`：更慢（~40s）
- `BETTI_MATCHING_PARALLEL_DIM1=0`：更慢（~42s）
- `BETTI_MATCHING_BATCH_WORKERS=8/4`：更慢（~47s / ~62s）
- `MALLOC_ARENA_MAX=2`：本机更慢（~47s）

**结论**：full‑res topo 的核心瓶颈在 matcher 产生并处理海量 unmatched persistence pairs，Python 侧优化意义很小；能做的主要是让 CPU 并行调度更健康（避免 oversubscription/NUMA 抖动）。

---

## 4.1 量化：Full 160³ vs 拆成 8×80³（不 downsample）

脚本：`src/scripts/compare_topoloss_full_vs_split_80_ddp.py`

在本机硬件（2×52 核/Socket，208 threads；8×H20 GPU）上，使用真实模型输出与 full‑res（`downsample=1`）：

- `full.compute_matching_s`：约 `27.2s`
- `split.compute_matching_s`（8×80³）：约 `10.9s`（约 `0.41×`，即 **~2.5× 更快**）
- `split.term_loss / full.term_loss`：约 `0.70×`（term‑weighted 口径下，loss 明显变小）
- `split.unmatched_total / full.unmatched_total`：约 `~1.00×`（unmatched 数量几乎不变，但匹配/配对坐标发生变化，导致 loss 变化）

> 解释：
> - “拆块”不会改变分辨率，但它把全局拓扑约束变成局部约束；loss 变小并不意味着拓扑更一致，而是说明**目标函数改变了**。
> - 速度更快主要来自两个方面：每个 block 的 cubical complex 更小 + 通过 `SPLIT_BM_BATCH_WORKERS` 做了更合适的 batch 并行调度（不改变结果，只改变调度）。

### 4.1.1 更硬的指标：跨 block 的 persistence pair 比例（full 160³ 上统计）

我们新增了一个更“结构化/可解释”的量化指标，用来回答：

> 当把 160³ 切成 `2×2×2` 个 `80³` block 时，**有多少 persistence pair 的 birth 和 death 本来就跨越 block 边界**？

定义（以 `block_size=80` 为例）：
- 对每个 persistence pair（birth 坐标 `b`、death 坐标 `d`），计算它们分别落在 `2×2×2` 的哪个 block。
- 若 `block_id(b) != block_id(d)`，则记为 **cross‑block pair**。
- cross‑block 比例 = `cross_pairs / total_pairs`。

这项指标的意义：
- 如果 cross‑block 比例很高，则 “拆块计算 topo” 会**必然**丢失/扭曲大量全局拓扑特征（因为单个 80³ 内无法同时包含 birth+death）。
- 如果 cross‑block 比例很低，则说明大多数 pair 是局部的；拆块主要损失的是跨块的那部分全局结构。

实测（`8×DDP, per‑GPU bs=12, patch=160³, downsample=1`，对 `3 batches × 8 ranks` 汇总）：
- `input1_total`（prediction side：matched+unmatched）  
  - `cross/total = 152,624 / 10,986,057 = 1.39%`
- `input1_unmatched`（prediction side：unmatched only）  
  - `cross/total = 151,658 / 10,984,667 = 1.38%`
- `input1_matched`（prediction side：matched only）  
  - `cross/total = 966 / 1,390 = 69.50%`

解读（这是决定要不要拆块的关键）：
- **整体看**：prediction 的 persistence pair 只有 ~`1.4%` 是跨块的（绝大多数 pair 很局部）。
- **但“matched pairs”非常不一样**：被 matcher 对齐到 GT 的那部分 topo 特征里，**~70% 是跨块的**。  
  这意味着：如果你把 topo loss 改成 `sum(8×80³ topo)`，很大概率会显著削弱甚至破坏 “全局拓扑一致性” 的监督信号（因为最“像 GT” 的那部分特征，经常是跨 block 的全局特征）。

复现命令：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
BM_PIN_CPU=1 BM_NUMA_MEM=1 BETTI_MATCHING_DIM1_FORCE_ASYNC=1 \
SPLIT_BM_BATCH_WORKERS=24 \
TOPO_INCLUDE_INPUT2_UNMATCHED=1 \
torchrun --standalone --nproc_per_node=8 src/scripts/compare_topoloss_full_vs_split_80_ddp.py
```

## 4.2 训练 step wall time：full 160³ vs split 8×80³

脚本：`src/scripts/benchmark_topoloss_patch_ddp_split80.py`

代表性结果（8 卡 DDP、per‑GPU bs=12、full‑res，`SPLIT_BM_BATCH_WORKERS=24`）：
- `no_topo`：`~2.72s/step`
- `topo_full(160³)`：`~35.47s/step`（added `+32.75s`）
- `topo_split(8×80³)`：`~22.42s/step`（added `+19.69s`）
- full -> split 的 step speedup：`~1.58×`

> 注意：split 的 step 变快，但它不是等价实现；它改变了 loss 定义与跨 block 的全局拓扑约束。

## 5. “巨量 CPU 核心”应该怎么用（不改变结果）

在 DDP（8 进程）下，CPU 的正确用法是：

1) **把 PyTorch/NumPy/BLAS 的线程关掉**（或限制为 1）  
   让 Betti‑Matching 的线程拥有稳定的 CPU 资源，避免三重嵌套并行（DDP×BLAS×matcher）导致抖动。

2) **NUMA/绑核**（`BM_PIN_CPU=1`）  
   把每个 rank 固定到一段 CPU，减少跨 socket 的缓存/带宽争用。

3) **不要盲目限制 matcher 并行度**（`BETTI_MATCHING_BATCH_WORKERS`）  
   本机实测限制 batch 并行会显著变慢。

---

## 6. Full‑res 每步 topo 的微调超参建议（基于真实 batch 探针）

这里给出一个“**不 downsample、不拆块、每 step 计算 full batch topo**”的可落地起始方案，目标是：不破坏当前 Dice 表现的前提下，给 topo loss 一个稳定且可控的梯度信号。

### 6.1 loss 设计（先保证可跑）

1) **强烈建议 `use_background=True`（在背景场上做 topo）**  
我们在同一批真实 logits/labels 上做了对照：
- `use_background=True`：full‑res bs=12 的 `compute_matching` 约 `~23–27s`
- `use_background=False`：full‑res bs=12 的 `compute_matching` 约 `~306s`（≈ **10× 更慢**）

结论：前景场的拓扑复杂度会让 matcher 时间爆炸；在“每步 full topo”约束下基本不可用。

2) `include_input1_unmatched_pairs`（是否包含 prediction side unmatched）  
在同一批真实输出上，`include_input1_unmatched_pairs=False` 可带来约 `~10–15%` 的 matcher 时间下降；并且在该 batch 上 loss/梯度几乎不变（因为 unmatched pairs 的 (birth-death) 差值非常小）。  
这对“从强 ckpt 进行 topo 微调”很常见：模型已经很好，unmatched 往往是低 persistence 的小特征。

如果你发现 topo error 主要来自“明显的 spurious loop/handle”，再把它打开即可（代价是更慢）。

### 6.2 topo 权重（不要按 loss 数值调，要按梯度调）

在真实 batch（`160³`, `bs=12`, `epoch_183_dice_0.5794.ckpt`）上，我们测到：
- `seg_loss ≈ 0.65`
- `topo_loss ≈ 0.45`

但更关键的是梯度尺度：topo loss 在 birth/death 坐标上会产生**非常尖锐的梯度**（稀疏但峰值巨大）。  
用 “对 `logits0` 的梯度 L2 范数” 做尺度对齐时，`topo_grad_l2 / seg_grad_l2 ≈ 582×`。

因此建议的起始 topo 权重不是 `1e-2/1e-1`，而是在 **`1e-3` 量级**：
- 让 `TOPO_WEIGHT ≈ 1e-3`：weighted topo-grad 的 L2 大致与（DS 缩放后的）seg-grad 可比。
- 为稳定性，建议做一个 very short warmup（例如 100 steps），从小权重逐步爬到 `1e-3`。

### 6.3 学习率与训练策略（目标是“少步、稳步”）

建议从 **微调** 角度出发：
- `lr = 1e-4`（比 baseline `5e-4` 更保守，避免 topo 梯度尖峰导致参数抖动）
- `gradient_clip_val = 1.0` 保持开启（抵御 topo 梯度峰值）
- epoch/iters 不需要很大：因为每步非常贵，更推荐先跑一个短阶段验证趋势（比如总 200–500 steps），再决定是否继续。

对应脚本参考：`src/scripts/train_patch_topo.py`（已经按“每步 full topo”约束改为默认配置）。

---

## 7. 下一步：等价前提下继续榨性能（建议方向）

下面这些方向仍然不改变数学结果，但需要更深入的工程工作：

1) dim1 内部 async：`BETTI_MATCHING_DIM1_FORCE_ASYNC=1` 已验证可带来小幅收益（本机 `~2%`）。
2) 如果结果仍然在 `compute_matching` 内，进一步用 `perf` 采样热点（排序/并查集/内存分配/遍历等），再决定是否做：
   - 更少的临时分配（`reserve()`/复用 buffer）
   - 把 `std::async` 改成线程池（减少线程创建开销）
   - NUMA-aware allocator（如果可用）

> 注意：任何会改变 pair 集合（例如阈值化、平滑、删 unmatched、改 filtration）都属于“训练目标改变”，不在“计算等价”范围内。
