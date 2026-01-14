"""
下载 Vesuvius 未标注数据用于自监督预训练
直接从远程 zarr 读取 → 切 160³ blocks → 过滤有效 → 保存 uint8 npy
"""

import numpy as np
import requests
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import threading
import numcodecs

from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    MofNCompleteColumn,
)
from rich.panel import Panel
from rich.table import Table
from rich import box

# ==================== 配置 ====================
OUTPUT_DIR = Path("../../../data/ssl_unlabeled")  # 相对于脚本位置
BLOCK_SIZE = 160
VALID_THRESHOLD = 0.1  # >10% 非空才保存
N_WORKERS = 8  # 并行下载线程数
TIMEOUT = 60  # 请求超时秒数

# 要下载的卷轴 (选择性下载，控制在 ~900 GB)
VOLUMES = {
    "PHerc0139": "https://data.aws.ash2txt.org/samples/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
    "PHerc0175A": "https://data.aws.ash2txt.org/samples/PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr/0",
    "PHerc0332": "https://data.aws.ash2txt.org/samples/PHerc0332/volumes/20231117143551-7.910um-53keV-masked.zarr/0",
    "PHerc1667": "https://data.aws.ash2txt.org/samples/PHerc1667/volumes/20231117161658-7.910um-53keV-masked.zarr/0",
}

console = Console()


class ZarrReader:
    """用 requests 读取远程 zarr 数据"""

    def __init__(self, base_url):
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()

        # 读取元数据
        zarray = self._fetch_json('.zarray')
        self.shape = tuple(zarray['shape'])
        self.chunks = tuple(zarray['chunks'])
        self.dtype = np.dtype(zarray['dtype'])

        # 压缩器
        compressor_config = zarray.get('compressor')
        if compressor_config:
            self.compressor = numcodecs.get_codec(compressor_config)
        else:
            self.compressor = None

    def _fetch_json(self, path):
        url = f"{self.base_url}/{path}"
        resp = self.session.get(url, timeout=TIMEOUT)
        resp.raise_for_status()
        return json.loads(resp.content)

    def _fetch_chunk(self, chunk_coords):
        """获取单个 chunk"""
        path = '/'.join(str(c) for c in chunk_coords)
        url = f"{self.base_url}/{path}"
        resp = self.session.get(url, timeout=TIMEOUT)
        resp.raise_for_status()

        data = resp.content
        if self.compressor:
            data = self.compressor.decode(data)

        arr = np.frombuffer(data, dtype=self.dtype).reshape(self.chunks)
        return arr

    def read_block(self, z_start, y_start, x_start, size):
        """读取任意位置的 block (可能跨多个 chunks)"""
        cz, cy, cx = self.chunks
        result = np.zeros((size, size, size), dtype=self.dtype)

        # 计算涉及的 chunk 范围
        z_end, y_end, x_end = z_start + size, y_start + size, x_start + size

        for czi in range(z_start // cz, (z_end - 1) // cz + 1):
            for cyi in range(y_start // cy, (y_end - 1) // cy + 1):
                for cxi in range(x_start // cx, (x_end - 1) // cx + 1):
                    # chunk 在全局坐标中的范围
                    chunk_z0, chunk_y0, chunk_x0 = czi * cz, cyi * cy, cxi * cx
                    chunk_z1, chunk_y1, chunk_x1 = chunk_z0 + cz, chunk_y0 + cy, chunk_x0 + cx

                    # 重叠区域 (全局坐标)
                    oz0 = max(z_start, chunk_z0)
                    oy0 = max(y_start, chunk_y0)
                    ox0 = max(x_start, chunk_x0)
                    oz1 = min(z_end, chunk_z1)
                    oy1 = min(y_end, chunk_y1)
                    ox1 = min(x_end, chunk_x1)

                    # 获取 chunk
                    chunk_data = self._fetch_chunk((czi, cyi, cxi))

                    # 复制到结果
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


console = Console()


class DownloadStats:
    """线程安全的下载统计"""
    def __init__(self):
        self.saved = 0
        self.empty = 0
        self.errors = 0
        self.bytes_saved = 0
        self.lock = threading.Lock()

    def add_saved(self, size_bytes):
        with self.lock:
            self.saved += 1
            self.bytes_saved += size_bytes

    def add_empty(self):
        with self.lock:
            self.empty += 1

    def add_error(self):
        with self.lock:
            self.errors += 1


def download_block(reader: ZarrReader, z, y, x, output_path, stats: DownloadStats, retries=3):
    """下载单个 block，检查有效性，保存"""
    for attempt in range(retries):
        try:
            block = reader.read_block(z, y, x, BLOCK_SIZE)

            # 检查有效性
            valid_ratio = (block > 0).sum() / block.size
            if valid_ratio < VALID_THRESHOLD:
                stats.add_empty()
                return "empty"

            # 保存
            np.save(output_path, block.astype(np.uint8))
            stats.add_saved(block.nbytes)
            return "saved"

        except Exception as e:
            if attempt == retries - 1:
                stats.add_error()
                return f"error"
            time.sleep(2)

    stats.add_error()
    return "failed"


def process_volume(name, url, overall_progress, overall_task):
    """处理单个卷轴"""
    console.print(f"\n[bold cyan]━━━ {name} ━━━[/bold cyan]")

    # 创建输出目录
    vol_dir = OUTPUT_DIR / name
    vol_dir.mkdir(parents=True, exist_ok=True)

    # 打开远程 zarr
    with console.status(f"[yellow]连接 {name}...[/yellow]"):
        reader = ZarrReader(url)
    D, H, W = reader.shape
    console.print(f"  Shape: [green]{D} × {H} × {W}[/green]")
    console.print(f"  Chunks: [green]{reader.chunks}[/green]")

    # 计算 block 位置
    z_positions = list(range(0, D - BLOCK_SIZE + 1, BLOCK_SIZE))
    y_positions = list(range(0, H - BLOCK_SIZE + 1, BLOCK_SIZE))
    x_positions = list(range(0, W - BLOCK_SIZE + 1, BLOCK_SIZE))

    total_blocks = len(z_positions) * len(y_positions) * len(x_positions)

    # 生成任务列表
    tasks = []
    for z in z_positions:
        for y in y_positions:
            for x in x_positions:
                block_id = f"{z:05d}_{y:05d}_{x:05d}"
                output_path = vol_dir / f"{block_id}.npy"
                if not output_path.exists():
                    tasks.append((z, y, x, output_path))

    skipped = total_blocks - len(tasks)
    console.print(f"  Blocks: [blue]{total_blocks}[/blue] total, [yellow]{skipped}[/yellow] skipped, [green]{len(tasks)}[/green] to download")

    if not tasks:
        overall_progress.update(overall_task, advance=total_blocks)
        return DownloadStats()

    stats = DownloadStats()

    # 创建进度条
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    )

    with progress:
        task = progress.add_task(f"[cyan]{name}", total=len(tasks))

        with ThreadPoolExecutor(max_workers=N_WORKERS) as executor:
            futures = {
                executor.submit(download_block, reader, z, y, x, path, stats): (z, y, x)
                for z, y, x, path in tasks
            }

            for future in as_completed(futures):
                future.result()
                progress.update(task, advance=1)
                overall_progress.update(overall_task, advance=1)

    # 统计
    console.print(f"  Result: [green]✓ {stats.saved} saved[/green], [yellow]○ {stats.empty} empty[/yellow], [red]✗ {stats.errors} errors[/red]")
    if stats.bytes_saved > 0:
        console.print(f"  Size: [magenta]{stats.bytes_saved / 1e9:.2f} GB[/magenta]")

    return stats


def main():
    # 标题
    console.print(Panel.fit(
        "[bold white]Vesuvius Unlabeled Data Downloader[/bold white]\n"
        "[dim]Self-Supervised Learning Dataset[/dim]",
        border_style="cyan",
        box=box.DOUBLE,
    ))

    # 配置表
    config_table = Table(show_header=False, box=box.SIMPLE)
    config_table.add_column("Key", style="cyan")
    config_table.add_column("Value", style="green")
    config_table.add_row("Output", str(OUTPUT_DIR.resolve()))
    config_table.add_row("Block Size", f"{BLOCK_SIZE}³")
    config_table.add_row("Valid Threshold", f"{VALID_THRESHOLD:.0%}")
    config_table.add_row("Workers", str(N_WORKERS))
    config_table.add_row("Volumes", ", ".join(VOLUMES.keys()))
    console.print(config_table)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 预计算总任务数
    console.print("\n[yellow]Calculating total blocks...[/yellow]")
    total_tasks = 0
    volume_info = {}
    for name, url in VOLUMES.items():
        reader = ZarrReader(url)
        D, H, W = reader.shape
        n_blocks = (D // BLOCK_SIZE) * (H // BLOCK_SIZE) * (W // BLOCK_SIZE)
        volume_info[name] = {"shape": (D, H, W), "blocks": n_blocks}
        total_tasks += n_blocks
        console.print(f"  {name}: {n_blocks:,} blocks")

    console.print(f"[bold]Total: {total_tasks:,} blocks[/bold]\n")

    # 总进度条
    overall_progress = Progress(
        TextColumn("[bold magenta]Overall"),
        BarColumn(bar_width=50),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )

    all_stats = []

    with overall_progress:
        overall_task = overall_progress.add_task("Overall", total=total_tasks)

        for name, url in VOLUMES.items():
            stats = process_volume(name, url, overall_progress, overall_task)
            all_stats.append((name, stats))

    # 最终汇总
    console.print("\n")
    summary_table = Table(title="[bold]Download Summary[/bold]", box=box.ROUNDED)
    summary_table.add_column("Volume", style="cyan")
    summary_table.add_column("Saved", style="green", justify="right")
    summary_table.add_column("Empty", style="yellow", justify="right")
    summary_table.add_column("Errors", style="red", justify="right")
    summary_table.add_column("Size (GB)", style="magenta", justify="right")

    total_saved = 0
    total_empty = 0
    total_errors = 0
    total_bytes = 0

    for name, stats in all_stats:
        summary_table.add_row(
            name,
            str(stats.saved),
            str(stats.empty),
            str(stats.errors),
            f"{stats.bytes_saved / 1e9:.2f}",
        )
        total_saved += stats.saved
        total_empty += stats.empty
        total_errors += stats.errors
        total_bytes += stats.bytes_saved

    summary_table.add_section()
    summary_table.add_row(
        "[bold]TOTAL[/bold]",
        f"[bold]{total_saved}[/bold]",
        f"[bold]{total_empty}[/bold]",
        f"[bold]{total_errors}[/bold]",
        f"[bold]{total_bytes / 1e9:.2f}[/bold]",
    )

    console.print(summary_table)
    console.print(f"\n[bold green]✓ Download complete![/bold green]")
    console.print(f"[dim]Output: {OUTPUT_DIR.resolve()}[/dim]")


if __name__ == "__main__":
    main()
