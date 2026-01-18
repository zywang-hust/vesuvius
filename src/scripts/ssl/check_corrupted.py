"""检查损坏的 tif 文件（多线程 + 进度条）"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import tifffile
from tqdm import tqdm

# ==================== 配置 ====================
DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "ash2txt" / "imagesTr"
NUM_WORKERS = 16
# ==============================================


def check_file(filepath: Path) -> tuple:
    """检查单个文件，返回 (文件名, 是否正常, shape/error)"""
    try:
        img = tifffile.imread(filepath)
        if img.ndim == 3:
            return (filepath.name, True, img.shape)
        else:
            return (filepath.name, False, f"2D: {img.shape}")
    except Exception as e:
        return (filepath.name, False, str(e))


def main():
    files = sorted(DATA_DIR.glob("*.tif"))
    print(f"检查目录: {DATA_DIR}")
    print(f"文件数量: {len(files)}")
    print(f"线程数: {NUM_WORKERS}")
    print()

    corrupted = []

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(check_file, f): f for f in files}

        for future in tqdm(as_completed(futures), total=len(files), desc="检查中"):
            name, ok, info = future.result()
            if not ok:
                corrupted.append((name, info))

    print(f"\n损坏文件: {len(corrupted)}")
    for name, info in sorted(corrupted):
        print(f"  {name}: {info}")

    # 保存到文件
    if corrupted:
        out_file = DATA_DIR.parent / "corrupted_files.txt"
        with open(out_file, "w") as f:
            for name, info in sorted(corrupted):
                f.write(f"{name}\t{info}\n")
        print(f"\n已保存到: {out_file}")


if __name__ == "__main__":
    main()
