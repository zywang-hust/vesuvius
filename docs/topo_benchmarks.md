# Topo Benchmarks 归档（Full‑Res / 8×DDP / bs=12）

本文件用于集中归档本仓库与 **Betti‑Matching topo loss** 相关的 benchmark / 对照脚本，避免散落在各处导致重复劳动。

核心前提（与你的真实训练一致）：
- patch=`160³`
- `downsample=1`（不允许降采样）
- 8×DDP
- per‑GPU `bs=12`
- “每 step full topo”时，瓶颈几乎都在 CPU 的 `compute_matching`

---

## 环境

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate ven
```

推荐的线程/NUMA设置（不改变数学结果，只改变调度）：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
BM_PIN_CPU=1 BM_NUMA_MEM=1 BETTI_MATCHING_DIM1_FORCE_ASYNC=1
```

---

## 1) 单机单卡：真实 patch + 真实 ckpt 输出（快速 sanity）

脚本：`src/scripts/benchmark_topoloss_patch.py`

用途：
- 用 `data/npy_fullres` 抽一批真实 patch
- 用 `epoch_183_dice_0.5794.ckpt` 做 forward
- 统计 topo loss 的耗时拆分：prepare_numpy / compute_matching / gather_reduce
- 对比 list-call 并行 vs 逐样本 sequential（解释多核收益）

运行：

```bash
python src/scripts/benchmark_topoloss_patch.py
```

---

## 2) 8×DDP：full‑res step time 对照（no_topo vs topo_full）

脚本：`src/scripts/benchmark_topoloss_patch_ddp_fullres.py`

用途：
- 在 **真实训练形态** 下测 step wall time（取 8 个 rank 的最大值）
- 输出 topo 内部 stats，定位最慢段

运行：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
BM_PIN_CPU=1 BM_NUMA_MEM=1 BETTI_MATCHING_DIM1_FORCE_ASYNC=1 \
torchrun --standalone --nproc_per_node=8 src/scripts/benchmark_topoloss_patch_ddp_fullres.py
```

---

## 3) split(8×80³) 对照：速度 vs 目标函数偏差（不等价）

脚本：`src/scripts/benchmark_topoloss_patch_ddp_split80.py`

用途：
- 测量 full 160³ topo vs split 8×80³ topo 的 step time 差异
- 注意：split 改变 loss 定义（丢失跨 block 的全局 topo 约束），仅作 runtime 对照

运行：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
BM_PIN_CPU=1 BM_NUMA_MEM=1 BETTI_MATCHING_DIM1_FORCE_ASYNC=1 \
SPLIT_BM_BATCH_WORKERS=24 \
torchrun --standalone --nproc_per_node=8 src/scripts/benchmark_topoloss_patch_ddp_split80.py
```

---

## 4) 更硬指标：full vs split 的 loss 偏差 + 跨 block pair 比例

脚本：`src/scripts/compare_topoloss_full_vs_split_80_ddp.py`

用途：
- 在同一批真实 logits/labels 上：
  - 计算 full 160³ topo loss
  - 计算 split 8×80³ topo loss（并给出 sum(block loss) 等聚合口径）
- 输出：
  - loss ratio
  - unmatched 数量变化
  - compute_matching 时间变化
  - **cross‑block persistence pair 比例**（决定拆块对“全局 topo 对齐”破坏有多大）

运行：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
BM_PIN_CPU=1 BM_NUMA_MEM=1 BETTI_MATCHING_DIM1_FORCE_ASYNC=1 \
SPLIT_BM_BATCH_WORKERS=24 \
torchrun --standalone --nproc_per_node=8 src/scripts/compare_topoloss_full_vs_split_80_ddp.py
```

