"""
Vesuvius SSL 数据流水线
Kaggle/Colab 环境：zarr 下载 → 内存队列 → 123云盘上传

特性：
- 零磁盘落地，内存队列控制在 ~1GB
- 320³ blocks
- 断点续传
- 生产者-消费者模型
"""

import io
import json
import hashlib
import threading
import queue
import time
import sys
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Set
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
import numcodecs

from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich import box

# ==================== 配置 ====================

# 123云盘凭证 (硬编码)
CLIENT_ID = "6386a924c02c4bbdb8d6c3544906297e"
CLIENT_SECRET = "ae6433fce0694947b82edc0272c8891e"

# API 端点
API_BASE = "https://open-api.123pan.cn"
UPLOAD_API_BASE = "https://open-api.123pan.com"

# Block 配置
BLOCK_SIZE = 320              # 320³
VALID_THRESHOLD = 0.1         # >10% 非空才上传

# 流水线配置 (保守内存使用)
N_DOWNLOADERS = 10            # 下载线程数
N_UPLOADERS = 4               # 上传线程数 (不宜太多，避免 429)
QUEUE_MAX_SIZE = 30           # 队列最大容量 (~1GB for 320³)

# 网络配置
DOWNLOAD_TIMEOUT = 120        # 下载超时 (320³ 需要更多时间)
UPLOAD_TIMEOUT = 180          # 上传超时
MAX_RETRIES = 3               # 最大重试次数

# Checkpoint 配置
CHECKPOINT_INTERVAL = 50      # 每 N 个 block 保存一次

# 要处理的 Volumes
VOLUMES = {
    "PHerc0139": "https://data.aws.ash2txt.org/samples/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
    "PHerc0175A": "https://data.aws.ash2txt.org/samples/PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr/0",
    "PHerc0332": "https://data.aws.ash2txt.org/samples/PHerc0332/volumes/20231117143551-7.910um-53keV-masked.zarr/0",
    "PHerc1667": "https://data.aws.ash2txt.org/samples/PHerc1667/volumes/20231117161658-7.910um-53keV-masked.zarr/0",
}


# ==================== 数据结构 ====================

@dataclass
class BlockData:
    """内存中的 block 数据"""
    volume: str
    block_id: str           # "00000_00000_00000"
    data: bytes             # npy 序列化后的字节
    md5: str                # 文件 MD5
    size: int               # 字节数
    retry_count: int = 0    # 重试次数


@dataclass
class PipelineStats:
    """流水线统计"""
    downloaded: int = 0
    uploaded: int = 0
    skipped_empty: int = 0
    skipped_exists: int = 0
    failed_download: int = 0
    failed_upload: int = 0
    reuse_count: int = 0    # 秒传次数
    bytes_uploaded: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def inc(self, field_name: str, value: int = 1):
        with self.lock:
            setattr(self, field_name, getattr(self, field_name) + value)


# ==================== Zarr 读取器 ====================

class ZarrReader:
    """远程 zarr 读取器"""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 VesuviusPipeline/1.0'
        })

        # 读取元数据
        zarray = self._fetch_json('.zarray')
        self.shape = tuple(zarray['shape'])
        self.chunks = tuple(zarray['chunks'])
        self.dtype = np.dtype(zarray['dtype'])

        # 压缩器
        compressor_config = zarray.get('compressor')
        self.compressor = numcodecs.get_codec(compressor_config) if compressor_config else None

        # Chunk 缓存 (LRU, 减少重复下载)
        self._chunk_cache: Dict[tuple, np.ndarray] = {}
        self._cache_lock = threading.Lock()
        self._cache_max_size = 50  # 最多缓存 50 个 chunks

    def _fetch_json(self, path: str) -> dict:
        url = f"{self.base_url}/{path}"
        resp = self.session.get(url, timeout=DOWNLOAD_TIMEOUT)
        resp.raise_for_status()
        return json.loads(resp.content)

    def _fetch_chunk(self, chunk_coords: tuple) -> np.ndarray:
        """获取单个 chunk (带缓存)。稀疏 zarr 的空 chunk 返回 404，视为全零"""
        with self._cache_lock:
            if chunk_coords in self._chunk_cache:
                return self._chunk_cache[chunk_coords]

        path = '/'.join(str(c) for c in chunk_coords)
        url = f"{self.base_url}/{path}"

        for attempt in range(MAX_RETRIES):
            try:
                resp = self.session.get(url, timeout=DOWNLOAD_TIMEOUT)

                # 404 = 稀疏 zarr 的空 chunk，返回全零
                if resp.status_code == 404:
                    return np.zeros(self.chunks, dtype=self.dtype)

                resp.raise_for_status()
                break
            except requests.exceptions.HTTPError as e:
                if e.response is not None and e.response.status_code == 404:
                    return np.zeros(self.chunks, dtype=self.dtype)
                if attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(2 ** attempt)
            except Exception as e:
                if attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(2 ** attempt)

        data = resp.content
        if self.compressor:
            data = self.compressor.decode(data)

        arr = np.frombuffer(data, dtype=self.dtype).reshape(self.chunks)

        # 缓存 (不缓存空 chunk)
        with self._cache_lock:
            if len(self._chunk_cache) >= self._cache_max_size:
                # 简单 FIFO 清理
                oldest = next(iter(self._chunk_cache))
                del self._chunk_cache[oldest]
            self._chunk_cache[chunk_coords] = arr

        return arr

    def read_block(self, z_start: int, y_start: int, x_start: int, size: int) -> np.ndarray:
        """读取任意位置的 block (可能跨多个 chunks)"""
        cz, cy, cx = self.chunks
        result = np.zeros((size, size, size), dtype=self.dtype)

        z_end, y_end, x_end = z_start + size, y_start + size, x_start + size

        for czi in range(z_start // cz, (z_end - 1) // cz + 1):
            for cyi in range(y_start // cy, (y_end - 1) // cy + 1):
                for cxi in range(x_start // cx, (x_end - 1) // cx + 1):
                    chunk_z0, chunk_y0, chunk_x0 = czi * cz, cyi * cy, cxi * cx
                    chunk_z1, chunk_y1, chunk_x1 = chunk_z0 + cz, chunk_y0 + cy, chunk_x0 + cx

                    oz0, oy0, ox0 = max(z_start, chunk_z0), max(y_start, chunk_y0), max(x_start, chunk_x0)
                    oz1, oy1, ox1 = min(z_end, chunk_z1), min(y_end, chunk_y1), min(x_end, chunk_x1)

                    chunk_data = self._fetch_chunk((czi, cyi, cxi))

                    result[
                        oz0 - z_start : oz1 - z_start,
                        oy0 - y_start : oy1 - y_start,
                        ox0 - x_start : ox1 - x_start,
                    ] = chunk_data[
                        oz0 - chunk_z0 : oz1 - chunk_z0,
                        oy0 - chunk_y0 : oy1 - chunk_y0,
                        ox0 - chunk_x0 : ox1 - chunk_x0,
                    ]

        return result

    def clear_cache(self):
        """清理缓存释放内存"""
        with self._cache_lock:
            self._chunk_cache.clear()


# ==================== 123云盘客户端 ====================

class YunPanClient:
    """123云盘 API 客户端"""

    def __init__(self):
        self.session = requests.Session()
        self.token = None
        self.token_expire = 0
        self._last_request_time = 0
        self._request_lock = threading.Lock()
        self._min_request_interval = 0.2  # 最小请求间隔 200ms

    def _rate_limit(self):
        """全局速率限制"""
        with self._request_lock:
            now = time.time()
            elapsed = now - self._last_request_time
            if elapsed < self._min_request_interval:
                time.sleep(self._min_request_interval - elapsed)
            self._last_request_time = time.time()

    def _request_with_retry(self, method: str, url: str, max_retries: int = 5, **kwargs) -> dict:
        """带重试的请求"""
        for attempt in range(max_retries):
            self._rate_limit()

            try:
                if method.upper() == "GET":
                    resp = self.session.get(url, **kwargs)
                else:
                    resp = self.session.post(url, **kwargs)

                data = resp.json()
                code = data.get("code", -1)

                # 成功
                if code == 0:
                    return data

                # 429 限流 - 等待后重试
                if code == 429 or resp.status_code == 429:
                    wait_time = (2 ** attempt) + 1  # 3, 5, 9, 17, 33 秒
                    print(f"[API] 429 限流，等待 {wait_time}s 后重试 ({attempt+1}/{max_retries})...")
                    time.sleep(wait_time)
                    continue

                # 其他错误 - 返回让调用者处理
                return data

            except requests.exceptions.RequestException as e:
                if attempt == max_retries - 1:
                    raise
                wait_time = 2 ** attempt
                print(f"[API] 网络错误: {e}，等待 {wait_time}s 后重试...")
                time.sleep(wait_time)

        raise RuntimeError(f"请求失败，已重试 {max_retries} 次")

    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "Platform": "open_platform",
            "Authorization": f"Bearer {self.token}" if self.token else "",
        }

    def ensure_token(self):
        """确保 token 有效"""
        if self.token and time.time() < self.token_expire - 3600:
            return

        data = self._request_with_retry(
            "POST",
            f"{API_BASE}/api/v1/access_token",
            json={"clientID": CLIENT_ID, "clientSecret": CLIENT_SECRET},
            headers={"Content-Type": "application/json", "Platform": "open_platform"},
        )

        if data.get("code") != 0:
            raise RuntimeError(f"获取 token 失败: {data}")

        self.token = data["data"]["accessToken"]
        # 解析过期时间
        self.token_expire = time.time() + 86400 * 30  # 假设 30 天

    def create_folder(self, name: str, parent_id: int = 0) -> int:
        """创建目录，返回目录 ID。如果已存在则返回已有目录 ID"""
        self.ensure_token()

        # 先尝试查找已存在的目录
        existing_id = self._find_folder(name, parent_id)
        if existing_id is not None:
            print(f"[目录] 已存在: {name} (ID: {existing_id})")
            return existing_id

        # 不存在则创建
        data = self._request_with_retry(
            "POST",
            f"{UPLOAD_API_BASE}/upload/v1/file/mkdir",
            json={"name": name, "parentID": parent_id},
            headers=self._headers(),
        )

        if data.get("code") != 0:
            # 可能在查找后被其他进程创建了
            msg = str(data.get("message", ""))
            if "已存在" in msg or "同名" in msg:
                existing_id = self._find_folder(name, parent_id)
                if existing_id is not None:
                    return existing_id
            raise RuntimeError(f"创建目录失败: {data}")

        return data["data"]["dirID"]

    def _find_folder(self, name: str, parent_id: int) -> Optional[int]:
        """查找目录，返回 ID 或 None (使用新版 API v2)"""
        self.ensure_token()

        last_file_id = None
        while True:
            params = {
                "parentFileId": parent_id,
                "limit": 100,
            }
            if last_file_id is not None:
                params["lastFileId"] = last_file_id

            # 新版 API 使用 .com 域名和 v2 路径
            data = self._request_with_retry(
                "GET",
                f"{UPLOAD_API_BASE}/api/v2/file/list",
                params=params,
                headers=self._headers(),
            )

            if data.get("code") != 0:
                print(f"[警告] 查找目录失败: {data}")
                return None

            result_data = data.get("data", {})
            file_list = result_data.get("fileList", [])

            for item in file_list:
                # 新版 API 返回字段: filename, fileId, type
                item_name = item.get("filename")
                item_type = item.get("type")
                item_id = item.get("fileId")

                if item_name == name and item_type == 1:  # type=1 是目录
                    return item_id

            # 检查是否还有下一页
            last_file_id = result_data.get("lastFileId")
            if last_file_id == -1 or last_file_id is None:
                break

        return None

    def upload_file(self, parent_id: int, filename: str, file_data: bytes, file_md5: str) -> dict:
        """
        上传文件完整流程
        返回: {"file_id": xxx, "reuse": True/False}
        """
        self.ensure_token()
        file_size = len(file_data)

        # Step 1: 创建文件 (检测秒传)
        data = self._request_with_retry(
            "POST",
            f"{UPLOAD_API_BASE}/upload/v2/file/create",
            json={
                "parentFileID": parent_id,
                "filename": filename,
                "etag": file_md5,
                "size": file_size,
            },
            headers=self._headers(),
        )

        if data.get("code") != 0:
            raise RuntimeError(f"创建文件失败: {data}")

        create_data = data["data"]

        # 秒传成功
        if create_data.get("reuse"):
            return {"file_id": create_data.get("fileID"), "reuse": True}

        # Step 2: 分片上传
        preupload_id = create_data["preuploadID"]
        slice_size = create_data["sliceSize"]
        servers = create_data.get("servers", [])

        if not servers:
            raise RuntimeError("没有获取到上传服务器")

        server = servers[0]

        # 分片
        for i in range(0, file_size, slice_size):
            slice_data = file_data[i:i + slice_size]
            slice_md5 = hashlib.md5(slice_data).hexdigest()
            slice_no = i // slice_size + 1

            for attempt in range(MAX_RETRIES):
                try:
                    self._rate_limit()
                    resp = self.session.post(
                        f"{server}/upload/v2/file/slice",
                        data={
                            "preuploadID": preupload_id,
                            "sliceNo": slice_no,
                            "sliceMD5": slice_md5,
                        },
                        files={"slice": ("slice", slice_data, "application/octet-stream")},
                        headers={
                            "Authorization": f"Bearer {self.token}",
                            "Platform": "open_platform",
                        },
                        timeout=UPLOAD_TIMEOUT,
                    )
                    resp_data = resp.json()

                    # 429 限流处理
                    if resp_data.get("code") == 429 or resp.status_code == 429:
                        wait_time = (2 ** attempt) + 1
                        print(f"[上传] 429 限流，等待 {wait_time}s...")
                        time.sleep(wait_time)
                        continue

                    if resp_data.get("code") == 0:
                        break
                    raise RuntimeError(f"分片上传失败: {resp_data}")
                except requests.exceptions.RequestException as e:
                    if attempt == MAX_RETRIES - 1:
                        raise
                    time.sleep(2 ** attempt)

        # Step 3: 确认完成
        for attempt in range(15):  # 增加重试次数
            self._rate_limit()
            try:
                resp = self.session.post(
                    f"{UPLOAD_API_BASE}/upload/v2/file/upload_complete",
                    json={"preuploadID": preupload_id},
                    headers=self._headers(),
                    timeout=30,
                )
                data = resp.json()
            except requests.exceptions.RequestException as e:
                time.sleep(2)
                continue

            code = data.get("code", -1)

            if code == 0:
                result = data.get("data", {})
                if result.get("completed"):
                    return {"file_id": result.get("fileID"), "reuse": False}

            if code == 20103:  # 文件正在校验中
                time.sleep(2)
                continue

            if code == 429:  # 限流
                wait_time = (2 ** min(attempt, 4)) + 1
                time.sleep(wait_time)
                continue

            raise RuntimeError(f"上传完成失败: {data}")

        raise RuntimeError("上传超时")


# ==================== Checkpoint 管理 ====================

class CheckpointManager:
    """断点续传管理"""

    def __init__(self, volume: str, checkpoint_dir: Path = Path(".")):
        self.volume = volume
        self.checkpoint_file = checkpoint_dir / f"checkpoint_{volume}.json"
        self.uploaded: Dict[str, dict] = {}  # block_id -> {file_id, md5}
        self.failed: Set[str] = set()
        self.lock = threading.Lock()
        self._dirty_count = 0

        self._load()

    def _load(self):
        """加载 checkpoint"""
        if self.checkpoint_file.exists():
            with open(self.checkpoint_file, 'r') as f:
                data = json.load(f)
                self.uploaded = data.get("uploaded", {})
                self.failed = set(data.get("failed", []))
                print(f"[Checkpoint] 已加载: {len(self.uploaded)} uploaded, {len(self.failed)} failed")

    def save(self, force: bool = False):
        """保存 checkpoint"""
        with self.lock:
            if not force and self._dirty_count < CHECKPOINT_INTERVAL:
                return

            data = {
                "version": 1,
                "volume": self.volume,
                "uploaded": self.uploaded,
                "failed": list(self.failed),
                "last_update": datetime.now().isoformat(),
            }

            with open(self.checkpoint_file, 'w') as f:
                json.dump(data, f, indent=2)

            self._dirty_count = 0

    def is_uploaded(self, block_id: str) -> bool:
        """检查是否已上传"""
        with self.lock:
            return block_id in self.uploaded

    def mark_uploaded(self, block_id: str, file_id: int, md5: str):
        """标记已上传"""
        with self.lock:
            self.uploaded[block_id] = {"file_id": file_id, "md5": md5}
            self._dirty_count += 1

        self.save()

    def mark_failed(self, block_id: str):
        """标记失败"""
        with self.lock:
            self.failed.add(block_id)
            self._dirty_count += 1

        self.save()


# ==================== 流水线 ====================

class Pipeline:
    """下载-上传流水线"""

    def __init__(self, volume: str, url: str, parent_dir_id: int, client: YunPanClient):
        self.volume = volume
        self.url = url
        self.parent_dir_id = parent_dir_id

        self.queue: queue.Queue[Optional[BlockData]] = queue.Queue(maxsize=QUEUE_MAX_SIZE)
        self.stats = PipelineStats()
        self.checkpoint = CheckpointManager(volume)

        self.reader: Optional[ZarrReader] = None
        self.uploader = client  # 共享客户端

        self._stop_event = threading.Event()
        self._download_done = threading.Event()

    def _generate_block_tasks(self) -> List[tuple]:
        """生成所有 block 任务"""
        D, H, W = self.reader.shape
        tasks = []

        for z in range(0, D - BLOCK_SIZE + 1, BLOCK_SIZE):
            for y in range(0, H - BLOCK_SIZE + 1, BLOCK_SIZE):
                for x in range(0, W - BLOCK_SIZE + 1, BLOCK_SIZE):
                    block_id = f"{z:05d}_{y:05d}_{x:05d}"

                    # 跳过已上传
                    if self.checkpoint.is_uploaded(block_id):
                        self.stats.inc("skipped_exists")
                        continue

                    tasks.append((z, y, x, block_id))

        return tasks

    def _download_worker(self, tasks: List[tuple], task_idx: threading.local):
        """下载工作线程"""
        while not self._stop_event.is_set():
            # 获取任务
            with task_idx.lock:
                if task_idx.idx >= len(tasks):
                    break
                z, y, x, block_id = tasks[task_idx.idx]
                task_idx.idx += 1

            try:
                # 下载 block
                block = self.reader.read_block(z, y, x, BLOCK_SIZE)

                # 检查有效性
                valid_ratio = (block > 0).sum() / block.size
                if valid_ratio < VALID_THRESHOLD:
                    self.stats.inc("skipped_empty")
                    del block
                    continue

                # 序列化到内存
                buffer = io.BytesIO()
                np.save(buffer, block.astype(np.uint8))
                data = buffer.getvalue()
                md5 = hashlib.md5(data).hexdigest()

                # 释放 numpy array
                del block
                buffer.close()

                # 放入队列 (阻塞等待)
                block_data = BlockData(
                    volume=self.volume,
                    block_id=block_id,
                    data=data,
                    md5=md5,
                    size=len(data),
                )
                self.queue.put(block_data, timeout=60)
                self.stats.inc("downloaded")

            except Exception as e:
                print(f"[Download] 错误 {block_id}: {e}")
                self.stats.inc("failed_download")
                self.checkpoint.mark_failed(block_id)

    def _upload_worker(self):
        """上传工作线程"""
        while not self._stop_event.is_set():
            try:
                # 从队列获取 (带超时)
                try:
                    block_data = self.queue.get(timeout=5)
                except queue.Empty:
                    if self._download_done.is_set() and self.queue.empty():
                        break
                    continue

                if block_data is None:
                    break

                # 上传
                success = False
                try:
                    result = self.uploader.upload_file(
                        parent_id=self.parent_dir_id,
                        filename=f"{block_data.block_id}.npy",
                        file_data=block_data.data,
                        file_md5=block_data.md5,
                    )

                    # 记录成功
                    self.checkpoint.mark_uploaded(
                        block_data.block_id,
                        result["file_id"],
                        block_data.md5,
                    )

                    self.stats.inc("uploaded")
                    self.stats.inc("bytes_uploaded", block_data.size)

                    if result["reuse"]:
                        self.stats.inc("reuse_count")

                    success = True

                except Exception as e:
                    print(f"[Upload] 错误 {block_data.block_id}: {e}")

                    # 重试 (注意：不要删除 data)
                    block_data.retry_count += 1
                    if block_data.retry_count < MAX_RETRIES:
                        try:
                            self.queue.put(block_data, timeout=10)
                        except queue.Full:
                            # 队列满了，放弃重试
                            self.stats.inc("failed_upload")
                            self.checkpoint.mark_failed(block_data.block_id)
                    else:
                        self.stats.inc("failed_upload")
                        self.checkpoint.mark_failed(block_data.block_id)

                # 只有成功或最终失败时才释放内存
                if success or block_data.retry_count >= MAX_RETRIES:
                    del block_data

                self.queue.task_done()

            except Exception as e:
                print(f"[Upload Worker] 异常: {e}")

    def _make_progress_table(self, total_tasks: int, elapsed: float) -> Table:
        """生成进度表格"""
        # 计算速度和 ETA
        uploaded = self.stats.uploaded
        done = uploaded + self.stats.skipped_empty + self.stats.failed_upload

        if elapsed > 0 and uploaded > 0:
            speed = uploaded / elapsed
            remaining = total_tasks - done
            eta_sec = remaining / speed if speed > 0 else 0
            eta_str = f"{eta_sec/60:.0f}m" if eta_sec < 3600 else f"{eta_sec/3600:.1f}h"
        else:
            speed = 0
            eta_str = "--"

        # 进度百分比
        progress_pct = done / total_tasks * 100 if total_tasks > 0 else 0

        # 队列状态
        queue_size = self.queue.qsize()
        queue_mb = queue_size * 33
        queue_bar = "█" * (queue_size * 20 // QUEUE_MAX_SIZE) + "░" * (20 - queue_size * 20 // QUEUE_MAX_SIZE)

        # 创建表格
        table = Table(box=box.ROUNDED, show_header=False, padding=(0, 1))
        table.add_column("Key", style="cyan", width=12)
        table.add_column("Value", style="green", width=15)
        table.add_column("Key", style="cyan", width=12)
        table.add_column("Value", style="green", width=15)

        table.add_row(
            "📥 下载", f"{self.stats.downloaded}",
            "📤 上传", f"{uploaded}",
        )
        table.add_row(
            "⚡ 秒传", f"{self.stats.reuse_count}",
            "⬚ 空块", f"{self.stats.skipped_empty}",
        )
        table.add_row(
            "⏭ 跳过", f"{self.stats.skipped_exists}",
            "❌ 失败", f"{self.stats.failed_download + self.stats.failed_upload}",
        )
        table.add_row("", "", "", "")
        table.add_row(
            "队列", f"{queue_bar}",
            "", f"{queue_size}/{QUEUE_MAX_SIZE} ({queue_mb}MB)",
        )
        table.add_row(
            "速度", f"{speed:.2f} blk/s",
            "ETA", eta_str,
        )
        table.add_row(
            "进度", f"{progress_pct:.1f}%",
            "耗时", f"{elapsed/60:.1f}m",
        )

        return Panel(table, title=f"[bold]{self.volume}[/bold] ({done}/{total_tasks})", border_style="blue")

    def _progress_reporter(self, total_tasks: int):
        """进度报告线程 (使用 rich)"""
        console = Console()
        start_time = time.time()

        with Live(console=console, refresh_per_second=2) as live:
            while not self._stop_event.is_set():
                elapsed = time.time() - start_time
                table = self._make_progress_table(total_tasks, elapsed)
                live.update(table)
                time.sleep(0.5)

    def run(self):
        """运行流水线"""
        console = Console()

        console.print(Panel.fit(
            f"[bold white]{self.volume}[/bold white]",
            title="🚀 Processing",
            border_style="cyan",
        ))

        # 初始化
        with console.status("[yellow]连接 zarr...[/yellow]"):
            self.reader = ZarrReader(self.url)
        D, H, W = self.reader.shape
        console.print(f"  📦 Shape: [green]{D} × {H} × {W}[/green]  Chunks: [green]{self.reader.chunks}[/green]")

        # 初始化上传客户端
        with console.status("[yellow]验证 123云盘...[/yellow]"):
            self.uploader.ensure_token()
        console.print(f"  ☁️  123云盘连接正常")

        # 生成任务
        with console.status("[yellow]生成任务列表...[/yellow]"):
            tasks = self._generate_block_tasks()
        total_blocks = (D // BLOCK_SIZE) * (H // BLOCK_SIZE) * (W // BLOCK_SIZE)
        console.print(f"  📋 总 blocks: [blue]{total_blocks}[/blue]  已完成: [yellow]{self.stats.skipped_exists}[/yellow]  待处理: [green]{len(tasks)}[/green]")

        if not tasks:
            console.print("[bold green]✓ 所有 blocks 已完成！[/bold green]")
            return

        console.print(f"  ⚙️  下载线程: [cyan]{N_DOWNLOADERS}[/cyan]  上传线程: [cyan]{N_UPLOADERS}[/cyan]  队列: [cyan]{QUEUE_MAX_SIZE}[/cyan]")
        console.print()

        # 共享任务索引
        class TaskIndex:
            def __init__(self):
                self.idx = 0
                self.lock = threading.Lock()

        task_idx = TaskIndex()

        # 启动线程
        download_threads = []
        for _ in range(N_DOWNLOADERS):
            t = threading.Thread(target=self._download_worker, args=(tasks, task_idx))
            t.start()
            download_threads.append(t)

        upload_threads = []
        for _ in range(N_UPLOADERS):
            t = threading.Thread(target=self._upload_worker)
            t.start()
            upload_threads.append(t)

        progress_thread = threading.Thread(target=self._progress_reporter, args=(len(tasks),))
        progress_thread.start()

        # 等待下载完成
        for t in download_threads:
            t.join()

        self._download_done.set()
        self.reader.clear_cache()  # 释放缓存

        # 等待上传完成
        for t in upload_threads:
            t.join()

        self._stop_event.set()
        progress_thread.join()

        # 保存 checkpoint
        self.checkpoint.save(force=True)

        # 打印统计
        console.print()
        summary = Table(title=f"[bold]✓ {self.volume} 完成[/bold]", box=box.ROUNDED)
        summary.add_column("指标", style="cyan")
        summary.add_column("数值", style="green", justify="right")

        summary.add_row("下载", str(self.stats.downloaded))
        summary.add_row("上传", str(self.stats.uploaded))
        summary.add_row("秒传", str(self.stats.reuse_count))
        summary.add_row("跳过 (空)", str(self.stats.skipped_empty))
        summary.add_row("跳过 (已存在)", str(self.stats.skipped_exists))
        summary.add_row("失败", str(self.stats.failed_download + self.stats.failed_upload))
        summary.add_row("上传量", f"{self.stats.bytes_uploaded / 1e9:.2f} GB")

        console.print(summary)


# ==================== 主函数 ====================

def run_pipeline(volume: str = None, all_volumes: bool = False):
    """
    运行流水线 (供 Colab/Jupyter 直接调用)

    用法:
        run_pipeline("PHerc0139")           # 处理单个 volume
        run_pipeline(all_volumes=True)      # 处理所有 volumes
    """
    console = Console()

    # 初始化 123云盘
    console.print("[yellow]初始化 123云盘...[/yellow]")
    client = YunPanClient()

    # 获取 token (带重试)
    for attempt in range(5):
        try:
            client.ensure_token()
            console.print("[green]Token 获取成功[/green]")
            break
        except Exception as e:
            if attempt == 4:
                raise
            wait_time = (2 ** attempt) + 1
            console.print(f"[red]Token 获取失败: {e}[/red]")
            console.print(f"等待 {wait_time}s 后重试...")
            time.sleep(wait_time)

    time.sleep(1)

    # 创建根目录
    root_dir_id = client.create_folder("ssl_unlabeled_320")
    console.print(f"根目录 ID: [cyan]{root_dir_id}[/cyan]")

    # 确定要处理的 volumes
    if volume:
        if volume not in VOLUMES:
            console.print(f"[red]未知 volume: {volume}[/red]")
            console.print(f"可用: {list(VOLUMES.keys())}")
            return
        volumes_to_process = {volume: VOLUMES[volume]}
    elif all_volumes:
        volumes_to_process = VOLUMES
    else:
        first = next(iter(VOLUMES.items()))
        volumes_to_process = {first[0]: first[1]}
        console.print(f"默认处理: [cyan]{first[0]}[/cyan]")

    # 处理每个 volume
    for vol_name, vol_url in volumes_to_process.items():
        vol_dir_id = client.create_folder(vol_name, root_dir_id)
        console.print(f"Volume 目录: [cyan]{vol_name}[/cyan] (ID: {vol_dir_id})")

        pipeline = Pipeline(vol_name, vol_url, vol_dir_id, client)
        pipeline.run()

    console.print("\n[bold green]✓ 全部完成![/bold green]")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Vesuvius SSL 数据流水线")
    parser.add_argument("--volume", type=str, help="处理指定 volume")
    parser.add_argument("--all", action="store_true", help="处理所有 volumes")
    parser.add_argument("--list", action="store_true", help="列出所有 volumes")

    # 使用 parse_known_args 忽略 Jupyter 的额外参数
    args, _ = parser.parse_known_args()

    if args.list:
        print("可用 Volumes:")
        for name, url in VOLUMES.items():
            print(f"  - {name}")
        return

    run_pipeline(volume=args.volume, all_volumes=args.all)


if __name__ == "__main__":
    main()
