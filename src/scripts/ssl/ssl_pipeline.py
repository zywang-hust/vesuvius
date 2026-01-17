"""
Vesuvius SSL 数据流水线
批量下载 → 打包 tar.gz → 上传
"""

import io
import json
import tarfile
import hashlib
import time
from pathlib import Path
from datetime import datetime
from typing import Optional, List
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
import numcodecs

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn, MofNCompleteColumn
from rich.table import Table
from rich.panel import Panel
from rich import box

# ==================== 配置 ====================

CLIENT_ID = "6386a924c02c4bbdb8d6c3544906297e"
CLIENT_SECRET = "ae6433fce0694947b82edc0272c8891e"

API_BASE = "https://open-api.123pan.cn"
UPLOAD_API_BASE = "https://open-api.123pan.com"

BLOCK_SIZE = 320
VALID_THRESHOLD = 0.1

BATCH_SIZE = 20           # 每批 blocks (小批次避免超时)
N_DOWNLOAD_WORKERS = 8

DOWNLOAD_TIMEOUT = 120
UPLOAD_TIMEOUT = 300      # 上传超时 5 分钟
SLICE_TIMEOUT = 120       # 分片超时 2 分钟
MAX_RETRIES = 3

# >>> 配置 <<<
PROCESS_VOLUME = "PHerc0139"

VOLUMES = {
    "PHerc0139": "https://data.aws.ash2txt.org/samples/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
    "PHerc0175A": "https://data.aws.ash2txt.org/samples/PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr/0",
    "PHerc0332": "https://data.aws.ash2txt.org/samples/PHerc0332/volumes/20231117143551-7.910um-53keV-masked.zarr/0",
    "PHerc1667": "https://data.aws.ash2txt.org/samples/PHerc1667/volumes/20231117161658-7.910um-53keV-masked.zarr/0",
}

console = Console()


# ==================== Zarr Reader ====================

class ZarrReader:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()

        zarray = self.session.get(f'{self.base_url}/.zarray', timeout=30).json()
        self.shape = tuple(zarray['shape'])
        self.chunks = tuple(zarray['chunks'])
        self.dtype = np.dtype(zarray['dtype'])

        compressor_config = zarray.get('compressor')
        self.compressor = numcodecs.get_codec(compressor_config) if compressor_config else None

    def _fetch_chunk(self, chunk_coords: tuple) -> np.ndarray:
        path = '/'.join(str(c) for c in chunk_coords)
        url = f'{self.base_url}/{path}'

        for attempt in range(MAX_RETRIES):
            try:
                resp = self.session.get(url, timeout=DOWNLOAD_TIMEOUT)
                if resp.status_code == 404:
                    return np.zeros(self.chunks, dtype=self.dtype)
                resp.raise_for_status()

                data = resp.content
                if self.compressor:
                    data = self.compressor.decode(data)
                return np.frombuffer(data, dtype=self.dtype).reshape(self.chunks)
            except Exception:
                if attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(2 ** attempt)

    def read_block(self, z: int, y: int, x: int, size: int) -> np.ndarray:
        cz, cy, cx = self.chunks
        result = np.zeros((size, size, size), dtype=self.dtype)
        z_end, y_end, x_end = z + size, y + size, x + size

        for czi in range(z // cz, (z_end - 1) // cz + 1):
            for cyi in range(y // cy, (y_end - 1) // cy + 1):
                for cxi in range(x // cx, (x_end - 1) // cx + 1):
                    chunk_z0, chunk_y0, chunk_x0 = czi * cz, cyi * cy, cxi * cx
                    chunk_z1, chunk_y1, chunk_x1 = chunk_z0 + cz, chunk_y0 + cy, chunk_x0 + cx

                    oz0, oy0, ox0 = max(z, chunk_z0), max(y, chunk_y0), max(x, chunk_x0)
                    oz1, oy1, ox1 = min(z_end, chunk_z1), min(y_end, chunk_y1), min(x_end, chunk_x1)

                    chunk_data = self._fetch_chunk((czi, cyi, cxi))
                    result[oz0-z:oz1-z, oy0-y:oy1-y, ox0-x:ox1-x] = chunk_data[oz0-chunk_z0:oz1-chunk_z0, oy0-chunk_y0:oy1-chunk_y0, ox0-chunk_x0:ox1-chunk_x0]

        return result


# ==================== 123云盘 ====================

class YunPanClient:
    def __init__(self):
        self.session = requests.Session()
        self.token = None
        self.token_expire = 0
        self._last_request = 0

    def _rate_limit(self):
        elapsed = time.time() - self._last_request
        if elapsed < 0.3:
            time.sleep(0.3 - elapsed)
        self._last_request = time.time()

    def _headers(self):
        return {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json", "Platform": "open_platform"}

    def ensure_token(self):
        if self.token and time.time() < self.token_expire - 300:
            return
        self._rate_limit()
        resp = self.session.post(f"{API_BASE}/api/v1/access_token", json={"clientID": CLIENT_ID, "clientSecret": CLIENT_SECRET}, headers={"Content-Type": "application/json", "Platform": "open_platform"})
        data = resp.json()
        if data.get("code") != 0:
            raise RuntimeError(f"Token失败: {data}")
        self.token = data["data"]["accessToken"]
        self.token_expire = time.time() + 86400

    def create_folder(self, name: str, parent_id: int = 0) -> int:
        self.ensure_token()
        existing = self._find_item(name, parent_id, item_type=1)
        if existing:
            return existing
        self._rate_limit()
        resp = self.session.post(f"{UPLOAD_API_BASE}/upload/v1/file/mkdir", json={"name": name, "parentID": parent_id}, headers=self._headers())
        data = resp.json()
        if data.get("code") != 0:
            raise RuntimeError(f"创建目录失败: {data}")
        return data["data"]["dirID"]

    def _find_item(self, name: str, parent_id: int, item_type: int = None) -> Optional[int]:
        last_file_id = None
        while True:
            self._rate_limit()
            params = {"parentFileId": parent_id, "limit": 100}
            if last_file_id:
                params["lastFileId"] = last_file_id
            resp = self.session.get(f"{UPLOAD_API_BASE}/api/v2/file/list", params=params, headers=self._headers())
            data = resp.json()
            if data.get("code") != 0:
                return None
            result = data.get("data", {})
            for item in result.get("fileList", []):
                if item.get("filename") == name:
                    if item_type is None or item.get("type") == item_type:
                        return item.get("fileId")
            last_file_id = result.get("lastFileId")
            if not last_file_id or last_file_id == -1:
                break
        return None

    def list_files(self, parent_id: int) -> set:
        """列出目录下所有文件名"""
        files = set()
        last_file_id = None
        while True:
            self._rate_limit()
            params = {"parentFileId": parent_id, "limit": 100}
            if last_file_id:
                params["lastFileId"] = last_file_id
            resp = self.session.get(f"{UPLOAD_API_BASE}/api/v2/file/list", params=params, headers=self._headers())
            data = resp.json()
            if data.get("code") != 0:
                break
            result = data.get("data", {})
            for item in result.get("fileList", []):
                if item.get("type") == 0:
                    files.add(item.get("filename"))
            last_file_id = result.get("lastFileId")
            if not last_file_id or last_file_id == -1:
                break
        return files

    def delete_file(self, file_id: int):
        self._rate_limit()
        self.session.post(f"{UPLOAD_API_BASE}/api/v1/file/trash", json={"fileIDs": [file_id]}, headers=self._headers())

    def upload_file(self, parent_id: int, filename: str, file_data: bytes, on_progress=None) -> dict:
        """上传文件，on_progress(current, total, status) 回调"""
        self.ensure_token()
        file_md5 = hashlib.md5(file_data).hexdigest()
        file_size = len(file_data)

        if on_progress:
            on_progress(0, 1, "创建")

        self._rate_limit()
        resp = self.session.post(f"{UPLOAD_API_BASE}/upload/v2/file/create", json={"parentFileID": parent_id, "filename": filename, "etag": file_md5, "size": file_size}, headers=self._headers())
        data = resp.json()

        if data.get("code") == 1 and "文件名重复" in data.get("message", ""):
            existing = self._find_item(filename, parent_id, item_type=0)
            if existing:
                self.delete_file(existing)
                time.sleep(1)
                return self.upload_file(parent_id, filename, file_data, on_progress)

        if data.get("code") != 0:
            raise RuntimeError(f"创建失败: {data}")

        create_data = data["data"]
        if create_data.get("reuse"):
            if on_progress:
                on_progress(1, 1, "秒传")
            return {"file_id": create_data.get("fileID"), "reuse": True}

        preupload_id = create_data["preuploadID"]
        slice_size = create_data["sliceSize"]
        server = create_data["servers"][0]
        total_slices = (file_size + slice_size - 1) // slice_size

        for i in range(0, file_size, slice_size):
            slice_data = file_data[i:i + slice_size]
            slice_md5 = hashlib.md5(slice_data).hexdigest()
            slice_no = i // slice_size + 1

            if on_progress:
                on_progress(slice_no, total_slices, f"上传")

            for attempt in range(MAX_RETRIES):
                self._rate_limit()
                try:
                    resp = self.session.post(f"{server}/upload/v2/file/slice", data={"preuploadID": preupload_id, "sliceNo": slice_no, "sliceMD5": slice_md5}, files={"slice": ("slice", slice_data, "application/octet-stream")}, headers={"Authorization": f"Bearer {self.token}", "Platform": "open_platform"}, timeout=SLICE_TIMEOUT)
                    if resp.json().get("code") == 0:
                        break
                except requests.exceptions.Timeout:
                    if attempt == MAX_RETRIES - 1:
                        raise
                time.sleep(2 ** attempt)

        if on_progress:
            on_progress(total_slices, total_slices, "确认")

        for _ in range(10):
            self._rate_limit()
            resp = self.session.post(f"{UPLOAD_API_BASE}/upload/v2/file/upload_complete", json={"preuploadID": preupload_id}, headers=self._headers())
            data = resp.json()
            if data.get("code") == 0 and data.get("data", {}).get("completed"):
                return {"file_id": data["data"]["fileID"], "reuse": False}
            time.sleep(1)

        raise RuntimeError("上传确认超时")


# ==================== 工具函数 ====================

def download_block(reader: ZarrReader, z: int, y: int, x: int) -> Optional[tuple]:
    try:
        block = reader.read_block(z, y, x, BLOCK_SIZE)
        if (block > 0).sum() / block.size < VALID_THRESHOLD:
            return None
        buffer = io.BytesIO()
        np.save(buffer, block.astype(np.uint8))
        return (f"{z:05d}_{y:05d}_{x:05d}", buffer.getvalue())
    except Exception as e:
        console.print(f"[red][下载] {z}_{y}_{x}: {type(e).__name__}[/red]")
        return None


def create_tar(blocks: List[tuple]) -> bytes:
    """无压缩 tar 打包（极快）"""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w') as tar:
        for block_id, data in blocks:
            info = tarfile.TarInfo(name=f"{block_id}.npy")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


# ==================== 主流程 ====================

volume = PROCESS_VOLUME
url = VOLUMES[volume]

console.print(Panel(f"[bold]Vesuvius SSL Pipeline[/bold]\n{volume}", box=box.DOUBLE))

# 初始化
client = YunPanClient()
client.ensure_token()
console.print("[green]✓[/green] Token")

root_dir_id = client.create_folder("ssl_unlabeled_320")
vol_dir_id = client.create_folder(volume, root_dir_id)
console.print(f"[green]✓[/green] 目录: {volume} (ID: {vol_dir_id})")

# 检查已上传
console.print("[yellow]检查已上传...[/yellow]")
uploaded_files = client.list_files(vol_dir_id)
uploaded_blocks = len(uploaded_files) * BATCH_SIZE  # 估算
console.print(f"[green]✓[/green] 已上传: ~{uploaded_blocks} blocks ({len(uploaded_files)} 批)")

# Zarr
console.print("[yellow]连接 zarr...[/yellow]")
reader = ZarrReader(url)
D, H, W = reader.shape
console.print(f"[green]✓[/green] Shape: {D} × {H} × {W}")

# 生成任务
all_tasks = [(z, y, x) for z in range(0, D - BLOCK_SIZE + 1, BLOCK_SIZE) for y in range(0, H - BLOCK_SIZE + 1, BLOCK_SIZE) for x in range(0, W - BLOCK_SIZE + 1, BLOCK_SIZE)]
total_blocks = len(all_tasks)
total_batches = (total_blocks + BATCH_SIZE - 1) // BATCH_SIZE

console.print(f"\n[bold]总 blocks: {total_blocks} | 每批: {BATCH_SIZE}[/bold]\n")

# 统计 (按 block)
stats = {"uploaded": 0, "skipped": 0, "empty": 0, "failed": 0, "bytes": 0}
start_time = time.time()
current_phase = ""  # 当前阶段

with Progress(
    SpinnerColumn(),
    TextColumn("[bold blue]{task.description}"),
    BarColumn(bar_width=30),
    MofNCompleteColumn(),
    TextColumn("•"),
    TextColumn("[yellow]{task.fields[phase]}[/yellow]"),
    TextColumn("•"),
    TimeElapsedColumn(),
    TextColumn("•"),
    TimeRemainingColumn(),
    TextColumn("• [cyan]{task.fields[speed]}[/cyan]"),
    console=console,
    refresh_per_second=4,
) as progress:

    main_task = progress.add_task(f"[cyan]{volume}", total=total_blocks, speed="--", phase="初始化")

    for batch_idx in range(total_batches):
        batch_tasks = all_tasks[batch_idx * BATCH_SIZE:(batch_idx + 1) * BATCH_SIZE]
        batch_name = f"batch_{batch_idx:04d}.tar"
        batch_size = len(batch_tasks)

        # 跳过已上传
        if batch_name in uploaded_files:
            stats["skipped"] += batch_size
            elapsed = time.time() - start_time
            total_done = stats["uploaded"] + stats["skipped"] + stats["empty"]
            speed = total_done / elapsed if elapsed > 0 else 0
            progress.update(main_task, completed=total_done, speed=f"{speed:.1f} blk/s", phase="跳过")
            continue

        # 下载 (实时更新进度)
        blocks = []
        dl_count = 0
        progress.update(main_task, phase=f"下载 0/{batch_size}")
        with ThreadPoolExecutor(max_workers=N_DOWNLOAD_WORKERS) as executor:
            futures = {executor.submit(download_block, reader, z, y, x): (z, y, x) for z, y, x in batch_tasks}
            for future in as_completed(futures):
                result = future.result()
                dl_count += 1
                if result:
                    blocks.append(result)
                else:
                    stats["empty"] += 1
                # 实时更新
                elapsed = time.time() - start_time
                total_done = stats["uploaded"] + stats["skipped"] + stats["empty"] + len(blocks)
                speed = total_done / elapsed if elapsed > 0 else 0
                progress.update(main_task, completed=total_done, speed=f"{speed:.1f} blk/s", phase=f"下载 {dl_count}/{batch_size}")

        if not blocks:
            continue

        # 打包
        progress.update(main_task, phase=f"打包 {len(blocks)}块")
        tar_data = create_tar(blocks)
        blocks_in_tar = len(blocks)
        tar_size_mb = len(tar_data) / 1e6
        del blocks

        # 上传回调
        def on_upload_progress(current, total, status):
            if status == "秒传":
                progress.update(main_task, phase=f"⚡秒传")
            elif status == "上传":
                progress.update(main_task, phase=f"上传 {current}/{total}")
            else:
                progress.update(main_task, phase=status)

        try:
            upload_start = time.time()
            result = client.upload_file(vol_dir_id, batch_name, tar_data, on_progress=on_upload_progress)
            upload_time = time.time() - upload_start

            stats["uploaded"] += blocks_in_tar
            stats["bytes"] += len(tar_data)

            # 更新进度
            elapsed = time.time() - start_time
            total_done = stats["uploaded"] + stats["skipped"] + stats["empty"]
            speed_mb = stats["bytes"] / elapsed / 1e6 if elapsed > 0 else 0
            speed_blk = total_done / elapsed if elapsed > 0 else 0

            if result.get("reuse"):
                progress.update(main_task, completed=total_done, speed=f"{speed_blk:.1f}blk/s {speed_mb:.1f}MB/s", phase="⚡秒传完成")
            else:
                progress.update(main_task, completed=total_done, speed=f"{speed_blk:.1f}blk/s {speed_mb:.1f}MB/s", phase=f"✓{tar_size_mb:.0f}MB")

        except Exception as e:
            console.print(f"[red][失败] {batch_name}: {e}[/red]")
            stats["failed"] += blocks_in_tar
            total_done = stats["uploaded"] + stats["skipped"] + stats["empty"] + blocks_in_tar
            progress.update(main_task, completed=total_done, phase="❌失败")

        del tar_data

# 汇总
elapsed = time.time() - start_time
console.print()
table = Table(title="[bold green]✓ 完成[/bold green]", box=box.ROUNDED)
table.add_column("指标", style="cyan")
table.add_column("数值", justify="right")
table.add_row("上传 blocks", str(stats["uploaded"]))
table.add_row("跳过 blocks", str(stats["skipped"]))
table.add_row("空 blocks", str(stats["empty"]))
table.add_row("失败 blocks", str(stats["failed"]))
table.add_row("上传量", f"{stats['bytes']/1e9:.2f} GB")
table.add_row("耗时", f"{elapsed/60:.1f} 分钟")
table.add_row("速度", f"{stats['uploaded']/elapsed:.1f} blk/s | {stats['bytes']/elapsed/1e6:.1f} MB/s" if elapsed > 0 else "--")
console.print(table)
