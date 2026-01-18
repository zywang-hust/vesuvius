#!/usr/bin/env python3
"""
上传文件到 123pan（分片上传）
"""

import hashlib
import json
import math
import time
from pathlib import Path

import requests

# ==================== 配置 ====================
# 要上传的文件
FILE_PATHS = [
    "/root/lanyun-tmp/kaggle/data/raw_merged_2485.tar.part_aa",
    "/root/lanyun-tmp/kaggle/data/raw_merged_2485.tar.part_ab",
    "/root/lanyun-tmp/kaggle/data/raw_merged_2485.tar.part_ac",
    "/root/lanyun-tmp/kaggle/data/raw_merged_2485.tar.part_ad",
    "/root/lanyun-tmp/kaggle/data/raw_merged_2485.tar.part_ae",
]

# 123pan API
PAN123_CLIENT_ID = "6386a924c02c4bbdb8d6c3544906297e"
PAN123_CLIENT_SECRET = "ae6433fce0694947b82edc0272c8891e"

# 目标目录 ID (0 = 根目录)
PARENT_DIR_ID = 0

# 分片大小 (64MB)
SLICE_SIZE = 64 * 1024 * 1024

UPLOAD_API_BASE = "https://open-api.123pan.com/upload"
# =============================================


class Pan123Uploader:
    def __init__(self):
        self.token = None
        self.session = requests.Session()

    def _headers(self):
        return {
            "Authorization": f"Bearer {self.token}",
            "Platform": "open_platform",
        }

    def get_token(self):
        resp = self.session.post(
            "https://open-api.123pan.com/api/v1/access_token",
            headers={"Platform": "open_platform", "Content-Type": "application/json"},
            json={"clientID": PAN123_CLIENT_ID, "clientSecret": PAN123_CLIENT_SECRET},
        )
        data = resp.json()
        if data.get("code") != 0:
            raise RuntimeError(f"获取 token 失败: {data}")
        self.token = data["data"]["accessToken"]
        print(f"Token 获取成功")

    def calc_md5(self, filepath: Path) -> str:
        print(f"计算 MD5: {filepath.name}")
        md5 = hashlib.md5()
        with open(filepath, "rb") as f:
            while chunk := f.read(8 * 1024 * 1024):
                md5.update(chunk)
        return md5.hexdigest()

    def create_upload(self, filepath: Path, file_md5: str) -> dict:
        file_size = filepath.stat().st_size
        resp = self.session.post(
            f"{UPLOAD_API_BASE}/v1/file/create",
            json={
                "parentFileId": PARENT_DIR_ID,
                "filename": filepath.name,
                "size": file_size,
                "md5": file_md5,
            },
            headers=self._headers(),
        )
        data = resp.json()
        if data.get("code") != 0:
            raise RuntimeError(f"创建上传失败: {data}")
        return data["data"]

    def get_upload_url(self, preupload_id: str, slice_no: int) -> dict:
        resp = self.session.post(
            f"{UPLOAD_API_BASE}/v1/file/get_upload_url",
            json={"preuploadID": preupload_id, "sliceNo": slice_no},
            headers=self._headers(),
        )
        data = resp.json()
        if data.get("code") != 0:
            raise RuntimeError(f"获取上传 URL 失败: {data}")
        return data["data"]

    def upload_slice(self, upload_url: str, data: bytes) -> bool:
        resp = self.session.put(upload_url, data=data, timeout=300)
        return resp.status_code == 200

    def complete_upload(self, preupload_id: str) -> dict:
        for i in range(120):  # 2 分钟超时
            resp = self.session.post(
                f"{UPLOAD_API_BASE}/v2/file/upload_complete",
                json={"preuploadID": preupload_id},
                headers=self._headers(),
                timeout=30,
            )
            data = resp.json()
            if data.get("code") == 0:
                if data["data"].get("completed"):
                    return data["data"]
            time.sleep(1)
        raise RuntimeError("上传完成确认超时")

    def upload_file(self, filepath: Path):
        filepath = Path(filepath)
        print(f"\n{'='*60}")
        print(f"上传: {filepath.name}")
        print(f"{'='*60}")

        # 状态文件
        state_file = filepath.with_suffix(filepath.suffix + ".upload_state.json")
        state = {}
        if state_file.exists():
            state = json.loads(state_file.read_text())

        # 计算 MD5
        file_md5 = state.get("file_md5")
        if not file_md5:
            file_md5 = self.calc_md5(filepath)
            state["file_md5"] = file_md5
            state["filepath"] = str(filepath)
            state["file_size"] = filepath.stat().st_size
            state_file.write_text(json.dumps(state, indent=2))

        # 创建上传任务
        preupload_id = state.get("preupload_id")
        if not preupload_id:
            print("创建上传任务...")
            result = self.create_upload(filepath, file_md5)
            if result.get("reuse"):
                print("秒传成功!")
                return result
            preupload_id = result["preuploadID"]
            state["preupload_id"] = preupload_id
            state["slice_size"] = result.get("sliceSize", SLICE_SIZE)
            state_file.write_text(json.dumps(state, indent=2))

        # 分片上传
        file_size = filepath.stat().st_size
        slice_size = state.get("slice_size", SLICE_SIZE)
        total_slices = math.ceil(file_size / slice_size)
        uploaded_slices = set(state.get("uploaded_slices", []))

        print(f"文件大小: {file_size / 1024**3:.2f} GB")
        print(f"分片: {total_slices} x {slice_size // 1024**2} MB")
        print(f"已上传: {len(uploaded_slices)} 片")

        with open(filepath, "rb") as f:
            for slice_no in range(1, total_slices + 1):
                if slice_no in uploaded_slices:
                    continue

                f.seek((slice_no - 1) * slice_size)
                chunk = f.read(slice_size)

                # 获取上传 URL
                url_data = self.get_upload_url(preupload_id, slice_no)
                upload_url = url_data["presignedURL"]

                # 上传
                for retry in range(3):
                    try:
                        if self.upload_slice(upload_url, chunk):
                            uploaded_slices.add(slice_no)
                            state["uploaded_slices"] = list(uploaded_slices)
                            state_file.write_text(json.dumps(state, indent=2))
                            print(f"  [{slice_no}/{total_slices}] OK")
                            break
                    except Exception as e:
                        print(f"  [{slice_no}/{total_slices}] 重试 {retry+1}: {e}")
                        time.sleep(2)

        # 完成上传
        print("确认上传完成...")
        result = self.complete_upload(preupload_id)
        print(f"上传成功! fileID: {result.get('fileID')}")

        # 清理状态文件
        state_file.unlink(missing_ok=True)
        return result


def main():
    uploader = Pan123Uploader()
    uploader.get_token()

    for fp in FILE_PATHS:
        if not Path(fp).exists():
            print(f"跳过不存在: {fp}")
            continue
        uploader.upload_file(fp)

    print("\n" + "=" * 60)
    print("全部完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
