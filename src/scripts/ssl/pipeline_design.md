# Vesuvius SSL 数据流水线设计

## 1. 概述

**目标**: 在 Kaggle/Colab 环境下，高效地从 AWS zarr 下载数据并上传到 123云盘

**核心策略**: 生产者-消费者流水线，内存缓冲，零磁盘落地

## 2. 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                         Pipeline                                 │
│                                                                  │
│  ┌─────────────┐     ┌─────────────┐     ┌─────────────┐        │
│  │ Downloaders │ ──► │   Queue     │ ──► │  Uploaders  │        │
│  │  (8 threads)│     │ (max=100)   │     │ (4 threads) │        │
│  └─────────────┘     └─────────────┘     └─────────────┘        │
│         │                   │                   │                │
│         ▼                   ▼                   ▼                │
│  ┌─────────────────────────────────────────────────────┐        │
│  │              Checkpoint Manager                      │        │
│  │  uploaded.json  ←──  periodic sync  ──►  123云盘     │        │
│  └─────────────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────────┘
```

## 3. 核心模块

### 3.1 ZarrDownloader (下载器)
- 从远程 zarr 读取 160³ blocks
- 验证有效性 (>10% 非空)
- 序列化为 bytes (不保存文件)
- 放入内存队列

### 3.2 YunPanUploader (上传器)
- 从队列取出 block
- 计算 MD5，尝试秒传
- 非秒传则分片上传
- 更新 checkpoint

### 3.3 CheckpointManager (断点管理)
- 记录已上传的 block_id
- 定期保存到本地 JSON
- 定期同步到 123云盘 (备份)
- 启动时加载，跳过已上传

## 4. 数据流

```
zarr chunk (压缩)
    │
    ▼ fetch + decompress
numpy array (160³ uint8)
    │
    ▼ validate (>10% non-zero)
    │
    ▼ np.save to BytesIO
bytes (~4 MB)
    │
    ▼ put to queue
Queue[BlockData]
    │
    ▼ get from queue
    │
    ▼ compute MD5
    │
    ├── reuse=True ──► 秒传成功
    │
    └── reuse=False ──► 分片上传 ──► upload_complete
```

## 5. 配置参数

```python
# Pipeline 配置
N_DOWNLOADERS = 8          # 下载线程数
N_UPLOADERS = 4            # 上传线程数
QUEUE_MAX_SIZE = 100       # 队列最大容量 (~400 MB)

# Block 配置
BLOCK_SIZE = 160           # 160³
VALID_THRESHOLD = 0.1      # >10% 非空

# 网络配置
DOWNLOAD_TIMEOUT = 60      # 下载超时
UPLOAD_TIMEOUT = 120       # 上传超时
MAX_RETRIES = 3            # 最大重试次数

# Checkpoint 配置
CHECKPOINT_INTERVAL = 100  # 每 100 个 block 保存一次
CHECKPOINT_SYNC_INTERVAL = 1000  # 每 1000 个 block 同步到云端
```

## 6. Checkpoint 格式

```json
{
  "version": 1,
  "volume": "PHerc0139",
  "cloud_dir_id": 12345678,
  "uploaded": {
    "00000_00000_00000": {"file_id": 123, "md5": "abc..."},
    "00000_00000_00160": {"file_id": 124, "md5": "def..."}
  },
  "failed": ["00160_00320_00000"],
  "stats": {
    "total_blocks": 23000,
    "uploaded": 5000,
    "skipped_empty": 15000,
    "failed": 10
  },
  "last_update": "2026-01-17T12:00:00Z"
}
```

## 7. 错误处理

| 错误类型 | 处理策略 |
|---------|---------|
| 下载超时 | 重试 3 次，指数退避 |
| 下载失败 | 跳过，记录到 failed |
| 上传超时 | 重试 3 次，指数退避 |
| 上传失败 | 放回队列尾部，最多重试 3 次 |
| Token 过期 | 自动刷新 |
| 网络断开 | 等待重连，最多 5 分钟 |

## 8. 性能估算

### 8.1 带宽假设
- 下载：50 MB/s (Kaggle/Colab AWS 同区域)
- 上传：20 MB/s (123云盘限制)

### 8.2 单 block 处理时间
- 下载 + 解压：~0.2s
- 上传 (4MB)：~0.2s
- 秒传命中：~0.05s

### 8.3 吞吐量
- 下载能力：~250 blocks/s (8 线程)
- 上传能力：~5 blocks/s (4 线程, 无秒传)
- 瓶颈：上传

### 8.4 单次运行
- 9 小时 = 32,400 秒
- 预计上传：~50,000 blocks (假设 50% 秒传)
- 足够完成所有 ~17,000 有效 blocks

## 9. 运行模式

### 9.1 首次运行
```bash
# Kaggle Notebook
!pip install numcodecs requests tqdm

# 设置凭证 (Kaggle Secrets)
import os
os.environ['YUNPAN_CLIENT_ID'] = userdata.get('YUNPAN_CLIENT_ID')
os.environ['YUNPAN_CLIENT_SECRET'] = userdata.get('YUNPAN_CLIENT_SECRET')

# 运行
!python ssl_pipeline.py --volume PHerc0139
```

### 9.2 断点续传
```bash
# 下载上次的 checkpoint
!python ssl_pipeline.py --volume PHerc0139 --resume
```

### 9.3 多 volume 顺序处理
```bash
# 自动处理所有 volumes
!python ssl_pipeline.py --all
```

## 10. 目录结构 (123云盘)

```
/ssl_unlabeled/
├── PHerc0139/
│   ├── 00000_00000_00000.npy
│   ├── 00000_00000_00160.npy
│   └── ...
├── PHerc0175A/
│   └── ...
├── PHerc0332/
│   └── ...
├── PHerc1667/
│   └── ...
└── checkpoints/
    ├── PHerc0139.json
    ├── PHerc0175A.json
    └── ...
```

## 11. 监控指标

实时显示:
- 下载速度 (blocks/s, MB/s)
- 上传速度 (blocks/s, MB/s)
- 队列深度
- 秒传命中率
- 预计剩余时间
- 已上传/总数

## 12. 安全考虑

1. **凭证管理**: 使用 Kaggle Secrets 或 Colab Secrets
2. **Token 不落盘**: 仅在内存中
3. **Checkpoint 加密**: 可选，防止泄露文件结构
