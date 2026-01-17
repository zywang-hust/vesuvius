"""
123 云盘 API 测试脚本
测试完整上传流程: 认证 → 创建目录 → 上传文件 → 验证
"""

import requests
import hashlib
import time
import tempfile
import numpy as np
from pathlib import Path

# ==================== 硬编码凭证 ====================
CLIENT_ID = "6386a924c02c4bbdb8d6c3544906297e"
CLIENT_SECRET = "ae6433fce0694947b82edc0272c8891e"

# API 端点 (注意: 不同操作用不同域名)
API_BASE = "https://open-api.123pan.cn"      # 认证、用户信息
UPLOAD_API_BASE = "https://open-api.123pan.com"  # 上传、文件操作

# ==================== 工具函数 ====================

def compute_md5(data: bytes) -> str:
    """计算 MD5"""
    return hashlib.md5(data).hexdigest()


def compute_file_md5(file_path: Path) -> str:
    """计算文件 MD5"""
    md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            md5.update(chunk)
    return md5.hexdigest()


# ==================== API 封装 ====================

class YunPan123Client:
    """123 云盘 API 客户端"""

    def __init__(self):
        self.session = requests.Session()
        self.token = None
        self.token_expire = 0

    def _headers(self):
        """带认证的请求头"""
        headers = {
            "Content-Type": "application/json",
            "Platform": "open_platform",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _request(self, method: str, endpoint: str, use_upload_api: bool = False, allow_codes: list = None, **kwargs):
        """统一请求处理"""
        base = UPLOAD_API_BASE if use_upload_api else API_BASE
        url = f"{base}{endpoint}"
        kwargs.setdefault("headers", self._headers())

        resp = self.session.request(method, url, **kwargs)
        print(f"  [{method}] {url} -> {resp.status_code}")

        try:
            data = resp.json()
        except:
            print(f"  响应内容: {resp.text[:500]}")
            raise

        # 允许特定的非0状态码
        allow_codes = allow_codes or []
        if data.get("code") != 0 and data.get("code") not in allow_codes:
            print(f"  ❌ 错误: {data}")
            raise RuntimeError(f"API 错误: {data.get('message', data)}")

        return data.get("data", data)

    # -------------------- 认证 --------------------

    def get_token(self):
        """获取访问令牌"""
        print("\n[1] 获取访问令牌...")

        data = self._request(
            "POST",
            "/api/v1/access_token",
            json={
                "clientID": CLIENT_ID,
                "clientSecret": CLIENT_SECRET,
            },
            headers={
                "Content-Type": "application/json",
                "Platform": "open_platform",
            },
        )

        self.token = data["accessToken"]

        # expiredAt 可能是时间戳字符串或秒数
        expired_at = data.get("expiredAt", "86400")
        if isinstance(expired_at, str):
            # 如果是时间戳字符串，直接解析
            try:
                self.token_expire = int(expired_at)
            except:
                self.token_expire = time.time() + 86400
        else:
            self.token_expire = time.time() + expired_at

        print(f"  ✅ Token 获取成功")
        print(f"  Token: {self.token[:20]}...")
        print(f"  expiredAt: {expired_at}")

        return self.token

    # -------------------- 用户信息 --------------------

    def get_user_info(self):
        """获取用户信息"""
        print("\n[2] 获取用户信息...")

        data = self._request("GET", "/api/v1/user/info")

        print(f"  ✅ 用户: {data.get('nickname', 'N/A')}")
        print(f"  UID: {data.get('uid', 'N/A')}")
        print(f"  空间: {data.get('spaceUsed', 0) / 1e9:.2f} GB / {data.get('spacePermanent', 0) / 1e9:.2f} GB")

        return data

    # -------------------- 文件列表 --------------------

    def list_files(self, parent_id: int = 0, limit: int = 10):
        """列出目录内容"""
        print(f"\n[3] 列出目录 (parentID={parent_id})...")

        data = self._request(
            "GET",
            "/api/v1/file/list",
            params={
                "parentFileId": parent_id,
                "limit": limit,
                "Page": 1,
                "OrderBy": "file_id",
                "OrderDirection": "desc",
            },
        )

        files = data.get("fileList") or data.get("InfoList") or []
        print(f"  ✅ 共 {len(files)} 个文件/目录")
        for f in files[:5]:
            ftype = "📁" if f.get("Type") == 1 else "📄"
            name = f.get("FileName") or f.get("filename") or "N/A"
            fid = f.get("FileId") or f.get("fileId")
            print(f"    {ftype} {name} (ID: {fid})")

        return files

    # -------------------- 创建目录 --------------------

    def create_folder(self, name: str, parent_id: int = 0):
        """创建目录"""
        print(f"\n[4] 创建目录: {name} (父目录ID={parent_id})...")

        data = self._request(
            "POST",
            "/upload/v1/file/mkdir",
            use_upload_api=True,
            json={
                "name": name,
                "parentID": parent_id,
            },
        )

        dir_id = data.get("dirID")
        print(f"  ✅ 目录创建成功, ID: {dir_id}")

        return dir_id

    # -------------------- 上传流程 --------------------

    def upload_request(self, parent_id: int, filename: str, file_md5: str, file_size: int):
        """
        创建上传请求 (检测秒传)
        返回: preuploadID, sliceSize, reuse 等
        """
        print(f"\n[5] 创建上传请求: {filename} ({file_size} bytes)...")

        data = self._request(
            "POST",
            "/upload/v2/file/create",
            use_upload_api=True,
            json={
                "parentFileID": parent_id,
                "filename": filename,
                "etag": file_md5,
                "size": file_size,
            },
        )

        if data.get("reuse"):
            print(f"  ⚡ 秒传成功! fileID: {data.get('fileID')}")
        else:
            print(f"  📤 需要上传, preuploadID: {data.get('preuploadID')}")
            print(f"  分片大小: {data.get('sliceSize', 'N/A')} bytes")

        return data

    def upload_slice(self, preupload_id: str, slice_no: int, slice_data: bytes, server_url: str):
        """
        上传单个分片
        API: POST {server}/upload/v2/file/slice
        """
        slice_md5 = compute_md5(slice_data)
        print(f"    上传分片 {slice_no} ({len(slice_data)} bytes, MD5: {slice_md5[:8]}...)...")

        # 分片上传使用 multipart/form-data
        url = f"{server_url}/upload/v2/file/slice"

        resp = self.session.post(
            url,
            data={
                "preuploadID": preupload_id,
                "sliceNo": slice_no,
                "sliceMD5": slice_md5,
            },
            files={
                "slice": ("slice", slice_data, "application/octet-stream"),
            },
            headers={
                "Authorization": f"Bearer {self.token}",
                "Platform": "open_platform",
            },
        )

        print(f"      -> {resp.status_code}")
        if resp.status_code != 200:
            print(f"      响应: {resp.text[:300]}")
            raise RuntimeError(f"分片上传失败: {resp.status_code}")

        data = resp.json()
        if data.get("code") != 0:
            raise RuntimeError(f"分片上传错误: {data}")

        return data

    def upload_complete(self, preupload_id: str):
        """
        上传完成确认
        API: POST /upload/v2/file/upload_complete
        code=20103 表示文件正在校验中，需要轮询
        """
        print(f"  [6] 确认上传完成...")

        # 允许 20103 (文件正在校验中)
        resp = self.session.post(
            f"{UPLOAD_API_BASE}/upload/v2/file/upload_complete",
            json={"preuploadID": preupload_id},
            headers=self._headers(),
        )

        data = resp.json()
        code = data.get("code", -1)

        if code == 0:
            result = data.get("data", {})
            if result.get("completed"):
                print(f"  ✅ 上传完成! fileID: {result.get('fileID')}")
            else:
                print(f"  ⏳ 处理中...")
            return result
        elif code == 20103:
            # 文件正在校验中
            print(f"  ⏳ 文件正在校验中...")
            return {"completed": False, "code": 20103}
        else:
            raise RuntimeError(f"上传完成失败: {data}")

    def get_upload_url(self):
        """获取上传地址"""
        print("\n[获取上传地址]...")

        data = self._request("GET", "/api/v1/upload/address")

        print(f"  上传地址: {data}")
        return data


# ==================== 测试流程 ====================

def test_auth():
    """测试认证"""
    print("=" * 50)
    print("测试 1: 认证流程")
    print("=" * 50)

    client = YunPan123Client()
    client.get_token()
    client.get_user_info()

    return client


def test_file_list(client: YunPan123Client):
    """测试文件列表"""
    print("\n" + "=" * 50)
    print("测试 2: 文件列表")
    print("=" * 50)

    client.list_files(parent_id=0)


def test_create_folder(client: YunPan123Client):
    """测试创建目录"""
    print("\n" + "=" * 50)
    print("测试 3: 创建目录")
    print("=" * 50)

    folder_name = f"ssl_test_{int(time.time())}"
    dir_id = client.create_folder(folder_name, parent_id=0)

    return dir_id


def test_upload_small_file(client: YunPan123Client, parent_id: int):
    """测试上传小文件 (完整流程)"""
    print("\n" + "=" * 50)
    print("测试 4: 上传小文件 (完整流程)")
    print("=" * 50)

    # 创建测试文件 (1KB 随机数据)
    test_data = np.random.randint(0, 256, size=(1024,), dtype=np.uint8).tobytes()
    file_md5 = compute_md5(test_data)
    filename = f"test_{int(time.time())}.bin"

    print(f"  测试文件: {filename}")
    print(f"  大小: {len(test_data)} bytes")
    print(f"  MD5: {file_md5}")

    # Step 1: 创建上传请求
    upload_info = client.upload_request(
        parent_id=parent_id,
        filename=filename,
        file_md5=file_md5,
        file_size=len(test_data),
    )

    # 如果秒传成功,直接返回
    if upload_info.get("reuse"):
        return upload_info.get("fileID")

    # Step 2: 分片上传
    preupload_id = upload_info.get("preuploadID")
    slice_size = upload_info.get("sliceSize", len(test_data))
    servers = upload_info.get("servers", [])

    if not servers:
        print("  ❌ 没有获取到上传服务器地址")
        return None

    server = servers[0]  # 使用第一个服务器
    print(f"  上传服务器: {server}")

    # 分片 (小文件只有一片)
    slices = []
    for i in range(0, len(test_data), slice_size):
        slices.append(test_data[i:i + slice_size])

    print(f"  分片数: {len(slices)}")

    for i, slice_data in enumerate(slices):
        client.upload_slice(preupload_id, i + 1, slice_data, server)

    # Step 3: 确认完成
    result = client.upload_complete(preupload_id)

    if result.get("completed"):
        return result.get("fileID")

    # 轮询等待完成
    for attempt in range(5):
        time.sleep(1)
        print(f"    轮询 {attempt + 1}/5...")
        result = client.upload_complete(preupload_id)
        if result.get("completed"):
            return result.get("fileID")

    print("  ❌ 上传超时")
    return None


def test_upload_block(client: YunPan123Client, parent_id: int):
    """测试上传 160³ block (完整流程)"""
    print("\n" + "=" * 50)
    print("测试 5: 上传 160³ block (完整流程)")
    print("=" * 50)

    # 创建模拟 block (160³ uint8 ≈ 4MB)
    block = np.random.randint(0, 256, size=(160, 160, 160), dtype=np.uint8)

    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f:
        np.save(f, block)
        temp_path = Path(f.name)

    # 读取文件内容
    file_data = temp_path.read_bytes()
    file_size = len(file_data)
    file_md5 = compute_md5(file_data)
    filename = f"block_test_{int(time.time())}.npy"

    print(f"  模拟 block: {filename}")
    print(f"  Shape: {block.shape}")
    print(f"  大小: {file_size / 1e6:.2f} MB")
    print(f"  MD5: {file_md5}")

    # 清理临时文件
    temp_path.unlink()

    # Step 1: 创建上传请求
    upload_info = client.upload_request(
        parent_id=parent_id,
        filename=filename,
        file_md5=file_md5,
        file_size=file_size,
    )

    if upload_info.get("reuse"):
        return upload_info.get("fileID")

    # Step 2: 分片上传
    preupload_id = upload_info.get("preuploadID")
    slice_size = upload_info.get("sliceSize", file_size)
    servers = upload_info.get("servers", [])

    if not servers:
        print("  ❌ 没有获取到上传服务器地址")
        return None

    server = servers[0]
    print(f"  上传服务器: {server}")

    # 分片
    slices = []
    for i in range(0, file_size, slice_size):
        slices.append(file_data[i:i + slice_size])

    print(f"  分片数: {len(slices)}")

    for i, slice_data in enumerate(slices):
        client.upload_slice(preupload_id, i + 1, slice_data, server)

    # Step 3: 确认完成
    result = client.upload_complete(preupload_id)

    if result.get("completed"):
        return result.get("fileID")

    # 轮询等待完成
    for attempt in range(5):
        time.sleep(1)
        print(f"    轮询 {attempt + 1}/5...")
        result = client.upload_complete(preupload_id)
        if result.get("completed"):
            return result.get("fileID")

    print("  ❌ 上传超时")
    return None


# ==================== 主函数 ====================

def main():
    print("=" * 60)
    print("       123 云盘 API 测试")
    print("=" * 60)
    print(f"Client ID: {CLIENT_ID[:8]}...")
    print(f"API Base: {API_BASE}")
    print()

    try:
        # 测试 1: 认证
        client = test_auth()

        # 测试 2: 文件列表
        test_file_list(client)

        # 测试 3: 创建目录
        dir_id = test_create_folder(client)

        # 测试 4: 上传小文件
        test_upload_small_file(client, dir_id)

        # 测试 5: 上传 block
        test_upload_block(client, dir_id)

        print("\n" + "=" * 60)
        print("✅ 所有基础测试完成!")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
