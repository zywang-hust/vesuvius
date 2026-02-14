#!/usr/bin/env python3
"""
列出 123pan 网盘上的文件
"""

import requests
from pathlib import Path

# 从 setup_data.py 复制的凭证
PAN123_CLIENT_ID = "6386a924c02c4bbdb8d6c3544906297e"
PAN123_CLIENT_SECRET = "ae6433fce0694947b82edc0272c8891e"


def get_token() -> str:
    r = requests.post(
        "https://open-api.123pan.com/api/v1/access_token",
        headers={"Platform": "open_platform", "Content-Type": "application/json"},
        json={"clientID": PAN123_CLIENT_ID, "clientSecret": PAN123_CLIENT_SECRET},
    )
    data = r.json()
    if data.get("code") != 0:
        raise RuntimeError(f"获取 token 失败: {data}")
    return data["data"]["accessToken"]


def list_files(token: str, parent_file_id: int = 0, page: int = 1, page_size: int = 100):
    """列出指定目录下的文件"""
    r = requests.get(
        "https://open-api.123pan.com/api/v1/file/list",
        headers={"Authorization": f"Bearer {token}", "Platform": "open_platform"},
        params={
            "parentFileId": parent_file_id,
            "page": page,
            "limit": page_size,
            "orderBy": "file_name",
            "orderDirection": "asc",
        },
    )
    data = r.json()
    if data.get("code") != 0:
        raise RuntimeError(f"列出文件失败: {data}")
    return data["data"]


def print_file_tree(token: str, parent_id: int = 0, prefix: str = "", name: str = "根目录"):
    """递归打印文件树"""
    print(f"{prefix}{name}/")

    page = 1
    while True:
        result = list_files(token, parent_id, page=page)
        files = result.get("fileList", [])

        if not files:
            break

        for i, file in enumerate(files):
            is_last = (i == len(files) - 1) and (page >= result.get("total", 0) // 100 + 1)
            connector = "└── " if is_last else "├── "
            extension = "    " if is_last else "│   "

            # API 返回的字段名
            file_name = file.get("filename")
            file_id = file.get("fileID")  # 注意是大写 ID
            file_type = file.get("type")
            file_size = file.get("size", 0)

            if file_type == 1:  # 文件夹
                print_file_tree(token, file_id, prefix + extension, f"{connector}{file_name}")
            else:  # 文件
                size_str = format_size(file_size)
                print(f"{prefix}{connector}{file_name} ({size_str}) [ID: {file_id}]")

        page += 1


def format_size(size_bytes: int) -> str:
    """格式化文件大小"""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.2f} PB"


def main():
    print("=" * 80)
    print("123pan 文件列表")
    print("=" * 80)

    print("\n获取 token...")
    token = get_token()
    print("✓ Token 获取成功\n")

    # 先打印根目录的原始数据，用于调试
    print("调试: 根目录原始数据")
    print("-" * 80)
    import json
    result = list_files(token, parent_file_id=0)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("-" * 80)

    print("\n文件树:")
    print("-" * 80)
    print_file_tree(token)
    print("-" * 80)

    print("\n完成!")


if __name__ == "__main__":
    main()
