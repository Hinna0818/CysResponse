import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".environment_check"
NAME = "UP000005640_9606_HUMAN_v6.tar"
URL = f"https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/{NAME}"
SIZE = 5177506304
BLOCK = 16 * 1024**2


def download(start):
    end = min(start + BLOCK, SIZE) - 1
    chunk = CACHE / "afdb_v6_chunks" / str(start)
    if chunk.exists() and chunk.stat().st_size == end - start + 1:
        return chunk
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))))
        staged = chunk.with_suffix(".part")
        stalled = 0
        while True:
            received = staged.stat().st_size if staged.exists() else 0
            cursor = start + received
            if cursor == end + 1:
                break
            if cursor > end:
                raise ValueError("缓存分段长度不符")
            segment_end = min(end, cursor + 2 * 1024**2 - 1)
            headers = {"Range": f"bytes={cursor}-{segment_end}", "Accept-Encoding": "identity"}
            try:
                with session.get(URL, headers=headers, timeout=(20, 90), stream=True) as response:
                    response.raise_for_status()
                    if response.headers.get("Content-Range") != f"bytes {cursor}-{segment_end}/{SIZE}":
                        raise ValueError("结构包分段范围或文件大小不符")
                    with staged.open("ab") as file:
                        for block in response.iter_content(64 * 1024):
                            file.write(block)
                if staged.stat().st_size != segment_end - start + 1:
                    raise ValueError("返回的数据长度与请求范围不符")
                stalled = 0
            except (requests.exceptions.ChunkedEncodingError, requests.ConnectionError,
                    requests.Timeout):
                current = staged.stat().st_size if staged.exists() else 0
                stalled = stalled + 1 if current == received else 0
                if stalled >= 8:
                    raise
                time.sleep(min(2**stalled, 20))
    if staged.stat().st_size != end - start + 1:
        raise ValueError("结构包分段下载不完整")
    staged.replace(chunk)
    return chunk


def main():
    cached = CACHE / "afdb_v6_chunks"
    cached.mkdir(parents=True, exist_ok=True)
    target = CACHE / NAME
    # 复用已完整取得的连续字节块。输出只追加已核对起止位置和长度的块。
    partial = CACHE / (NAME + ".part")
    if not target.exists() and partial.exists():
        with partial.open("rb") as src, target.open("xb") as dst:
            for _ in range(partial.stat().st_size // BLOCK):
                dst.write(src.read(BLOCK))
    offset = target.stat().st_size if target.exists() else 0
    if offset == SIZE:
        return
    if offset % BLOCK:
        raise ValueError("上次写入的归档未在完整块边界结束")
    with ThreadPoolExecutor(12) as pool, target.open("ab") as dst:
        for path in pool.map(download, range(offset, SIZE, BLOCK)):
            dst.write(path.read_bytes())
            dst.flush()
            os.fsync(dst.fileno())
            path.unlink()
            print(f"{dst.tell()}/{SIZE}", flush=True)
    if target.stat().st_size != SIZE:
        raise ValueError("结构包大小不符")


if __name__ == "__main__":
    main()
