# Repository Guidelines

## 项目概览
- Kaggle 任务：Vesuvius Challenge，3D CT 体素分割
- 主要脚本在 `src/scripts`，模型/数据/损失在 `src/`
- Lightning + MONAI 为主，训练/推理配置硬编码在脚本顶部

## 目录结构
- `src/`: 核心包
- `src/scripts/`: 全图训练/评估/推理入口
- `src/scripts/patch/`: patch 训练/推理入口
- `src/core/`: 模型工厂与指标
- `src/data/`: 数据集与预处理
- `src/losses/`: 自定义 loss
- `src/postprocess/`: 后处理（sheetness / frangi-like surfaceness）
- `kaggle/`: notebook 辅助脚本
- `docs/`: 额外说明
- `docs/profiling/`: Profiling 记录与结论
- `CLAUDE.md`: 仓库约定/背景说明

## Build / 安装
- 无统一 build step，主要为 Python 脚本

## 训练/推理/评估命令
- 默认从 `src/scripts` 运行
- 训练(全图): `python train.py --name my_experiment --offline`
- 训练(patch): `python patch/train_patch.py`
- Debug(2 batches): `python train.py --debug`
- 评估: `python evaluate.py`
- 官方指标评估(后处理): `python evaluate_postprocess.py`
- 后处理搜索(Frangi-like surfaceness): `python src/postprocess/search_postprocess_frangi_surf.py`
- 后处理搜索(官方指标): `python src/postprocess/search_postprocess_frangi_surf_official.py`
- 推理(全图): `python inference.py`
- 推理(patch): `python patch/inference_patch.py`
- Checkpoint 对比(官方指标, patch160): `python compare_checkpoints_official_patch160.py`
- Profiling 汇总: `python profile_summary.py [path|dir] --latest`
- 可视化弹性形变: `python visualize_elastic.py`
- 预处理(从 `src`): `python -m data.preprocess --size 160 --data_dir ../data/npy_320 --output_dir ../data/npy_160`

## 测试 / Lint / 单测
- 当前无 pytest/ruff/black 配置，也没有统一测试入口
- 快速验证训练逻辑: `python train.py --debug`
- 快速验证指标: `python evaluate.py`
- 若需要真正单测，建议后续引入 pytest（仓库目前未配置）

## 代码风格 - 通用
- 4 空格缩进；保持脚本单文件、自包含
- 配置常量放文件顶部、全大写
- 不主动引入复杂 CLI 参数；优先硬编码配置
- 输出放在 `visualizations/` 或 `export_*`
- 避免大范围重构，保持最小变更

## 代码风格 - Imports
- 顺序: 标准库 → 第三方 → 本地模块
- 需要设置 `PYTORCH_CUDA_ALLOC_CONF` 时必须在 import torch 之前
- 避免未使用 import，避免循环依赖

## 代码风格 - 路径与模块
- 脚本可用 `sys.path.insert(0, src)` 导入本地包
- 避免在脚本中改变全局工作目录
- `src/` 内部尽量用相对导入保持一致

## 代码风格 - 格式
- 不强制格式化工具；保持现有排版风格
- 行长按现有文件风格控制，不做大范围重排
- 注释简洁，解释“为何/如何”，避免描述显而易见代码

## 代码风格 - 命名
- 函数/变量: `snake_case`
- 类: `CamelCase`
- 常量: `UPPER_SNAKE_CASE`
- 路径优先使用 `Path`

## 代码风格 - 类型注解
- 当前仅部分模块使用 typing，保持一致即可
- 新增公共函数/类建议补充类型注解
- 可选值使用 `Optional[...]`，多返回值用 `Tuple[...]`
- 避免引入复杂泛型或运行时类型检查

## 代码风格 - 类型与形状
- Tensor 形状惯例: `(B, 1, D, H, W)`，不要随意 squeeze 通道维
- 标签值固定 `{0, 1, 2}`，`2` 为 ignore
- Image dtype: float16 加载，GPU 上 float32
- Label dtype: uint8 加载，loss 前转 long

## 代码风格 - 错误处理与日志
- 数据路径缺失时抛 `FileNotFoundError`，信息要包含路径
- 可选资源缺失（预训练权重等）用 `print` 提示并继续
- Lightning 训练指标优先用 `self.log`

## 代码风格 - 稳定性与数值
- ignore 区域必须通过 mask 排除
- Deep Supervision 时保持标签维度一致后再下采样
- 只在必要时使用 `torch.cuda.empty_cache()`

## 数据与流程约定
- `data.preprocess`：图像用 cubic，标签用 nearest
- GPU 增强在 `on_after_batch_transfer()` 中执行
- SegResNetDS 推理时取 `logits[0]`
- 评估指标计算耗时，避免频繁全量运行
- StepProfiler 产出 jsonl 在 `logs/profile/`，用 `src/scripts/profile_summary.py` 汇总

## 数据 I/O
- NPY 读取后保持 channel 维度，仅在可视化时 squeeze
- 写出 TIFF 时 dtype 为 uint8，尺寸与原始一致
- 导出时不创建额外目录结构，文件名保持纯数字

## 脚本与配置约定
- 每个脚本只做一件事，配置区放文件开头
- 训练/推理脚本默认在 `src/scripts` 下执行
- Debug 模式优先用于快速验证

## 运行与资源
- 默认避免运行长耗时训练或全量评估
- 需要跑重任务时先与用户确认
- 多 GPU / DDP 配置集中在脚本常量中
- 训练中显存紧张时优先减少 batch/patch
- `logs/` 已包含 `train.py` 5-fold 160 patch 训练产物（本地训练完成）

## 路径约定（常用本地目录）
- `data/raw/`: 原始 TIF
- `data/npy_160/` 或 `data/npy_320/`: 预处理 NPY
- `logs/`: 训练日志与 checkpoints
- `visualizations/`: 可视化输出
- `export_*`: 导出文件

## 依赖与环境
- 需要 CUDA GPU
- 主要依赖: `torch`, `pytorch_lightning`, `monai`, `numpy`, `scipy`, `tifffile`, `pandas`, `tqdm`
- 如存在 `topological-metrics-kaggle/`，安装: `pip install -e .`

## 提交与协作
- 提交信息格式: `Type: summary`（例如 `Fix: ...`）
- PR 建议包含动机、关键配置改动、指标对比

## Cursor / Copilot 规则
- 未发现 `.cursor/rules/`、`.cursorrules` 或 `.github/copilot-instructions.md`
- 若后续添加，请同步到本文件

## 常见坑
- SegResNetDS 不支持 `dropout_prob`
- `RandRotate90d` 的 `spatial_axes=(1, 2)` 表示 xy 平面
- 上采样到原始尺寸时需用真实 raw shape 计算 scale
- 数据样本 ID 是纯数字，不是 `scroll_id_xxx`

## Quick Reference
- 训练入口: `src/scripts/train.py`
- Patch 训练入口: `src/scripts/patch/train_patch.py`
- 评估入口: `src/scripts/evaluate.py`
- 后处理官方评估: `src/scripts/evaluate_postprocess.py`
- 推理入口: `src/scripts/inference.py`
- 后处理搜索(Frangi-like): `src/postprocess/search_postprocess_frangi_surf.py`
- 后处理搜索(官方指标): `src/postprocess/search_postprocess_frangi_surf_official.py`
- Checkpoint 对比(官方指标): `src/scripts/compare_checkpoints_official_patch160.py`
- Profiling 汇总: `src/scripts/profile_summary.py`
- 弹性形变可视化: `src/scripts/visualize_elastic.py`
- 数据集实现: `src/data/dataset.py`
- 模型工厂: `src/core/models.py`
- 损失函数: `src/losses/dice_focal.py`
