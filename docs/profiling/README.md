# 训练 Profiling 记录

本记录基于 `src/scripts/train.py` 的 StepProfiler 日志，目标是定位真实训练吞吐的瓶颈并验证可行改进方案。**未降级/替换 RandRotated**。

## 环境与方法
- 环境：8×H20，`torch==2.6.0+cu118`，conda env `ven`。
- 模型与数据：SegResNetDS，`data/npy_160_nearest`，`BATCH_SIZE=12`，全局 batch=96。
- Profiling：`PROFILE_ONLY=True`，warmup=5，steps=50，`PROFILE_SYNC_CUDA=True`。
- 日志位置：`src/logs/profile/*.jsonl`，汇总脚本 `src/scripts/profile_summary.py`。

## 采集与工具改动
- `src/core/callbacks.py`：StepProfiler 增加 `data_wait/io/aug/h2d` 等字段。
- `src/data/dataset.py`：返回 I/O 与增强计时；支持内存缓存与训练集 repeat（仅用于 profiling/训练策略）。
- `src/scripts/profile_summary.py`：汇总 JSONL profiling 指标。
- `src/scripts/train.py`：增加 profiling 开关与参数（workers/prefetch/cache/lazy/compile 等）。

## 指标说明
- `samples_per_s`：吞吐（全局样本/秒）。
- `data_wait_s`：每步等待数据的时间（`data_time - h2d`）。
- 关键观察：`data_wait` 的长尾集中在 `batch_idx=0`（epoch 首个 batch）。

## 实验结果概览
| 实验 | 关键配置 | samples/s(mean) | data_wait p90 | 结论 |
| --- | --- | ---:| ---:| --- |
| w8_p4_cache0 | w=8, p=4 | 54.70 | 3.3122 | 基线 |
| w12_p4_cache0 | w=12, p=4 | 54.74 | 3.0014 | 微增 |
| w12_p6_cache0 | w=12, p=6 | 55.91 | 3.4706 | 当前最优基线 |
| w16_p4_cache0 | w=16, p=4 | 54.15 | 3.0130 | 无收益 |
| w16_p6_cache0 | w=16, p=6 | 55.12 | 3.4321 | 无明显收益 |
| w12_p6_cache512 | cache=512 | 55.99 | 3.3699 | 收益极小 |
| w12_p6_threads1 | 全局 CPU 线程=1 | 53.96 | 3.3130 | 变慢 |
| w12_p6_compile | `torch.compile` | 54.69 | 3.4870 | 变慢 |
| w12_p6_lazyspatial | MONAI lazy | 54.34 | 3.2381 | 无收益 |
| w12_p6_workerthr1 | worker 线程=1 | 55.16 | 3.5122 | 无收益 |
| w12_p6_repeat10 | repeat=10 | 58.02 | 0.0021 | 长尾消失 |

## 分析过程摘要
- 对 `w12_p6_cache0.jsonl` 做 `batch_idx` 分桶：长尾几乎全部出现在 `batch_idx=0`。
- 排除 `batch_idx=0` 后，`data_wait` p90≈0.002s，说明稳定区间不存在数据加载瓶颈。
- `io_time` 与 `aug_time` 均值远低于长尾（毫秒级 vs 秒级），排除 I/O/增强为根因。

## 有效 vs 无效
有效：
- `prefetch_factor=6`（相对 p=4 有小幅提升）。
- 拉长 epoch（repeat=10）显著消除 `data_wait` 长尾并提升吞吐。

无效或负向：
- 增大 `num_workers` 到 16。
- 内存 cache（512）。
- 全局/worker 线程限制。
- `torch.compile`。
- MONAI `lazy_spatial`。

## data_wait 长尾根因
`data_wait` 的 p90/最大值几乎全部来自 **每个 epoch 的首个 batch**。由于当前每个 epoch 只有 ~6–7 步，epoch 边界（shuffle/worker 冷启动/缓存抖动）占比很高，导致长尾显著。排除 `batch_idx=0` 后，`data_wait` p90 约为 0.002s，说明 **并非 RandRotated 或增强慢**。

补充：基线 `w12_p6_cache0.jsonl` 中，非首 batch 的 `data_wait` p90≈0.0018s，长尾仅由首 batch 贡献。

## 关于“全量加载到 RAM”
- I/O 本身仅约 5–7ms（`io_time_s`），并不是长尾来源。
- 当前内存缓存是 **按 worker 复制**（多进程 DataLoader），全量缓存会被 `num_workers` 倍增，易占用大量内存。
- 缓存可以减少 I/O 抖动，但无法消除 epoch 首 batch 的冷启动等待；对长尾改善有限。

## 真实训练优化建议（不改 RandRotated）
1) **拉长 epoch**：设置 `REPEAT_TRAIN_DATASET>1`，同时按比例下调 `MAX_EPOCHS` 和 `WARMUP_EPOCHS`（保持总步数与学习率进度不变），降低 epoch 边界频率。  
2) **减少验证频率**：例如每 5 个 epoch 验证一次，降低短 epoch 的额外开销。  
3) 若考虑步数驱动训练，可保留 “虚拟 epoch” 以触发 `DistributedSampler.set_epoch`，避免数据顺序固定；增强随机性本身不依赖 epoch，仍然是逐样本随机。

## 复现/汇总命令
```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate ven
python src/scripts/train.py
python src/scripts/profile_summary.py src/logs/profile/w12_p6_cache0.jsonl
```
