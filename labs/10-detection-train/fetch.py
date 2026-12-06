"""取数：下载、校验 sha256、解包成 data/interim/{split}/{images,labels}。

Zenodo 的记录页与文件端点不是一个号：记录是 11375446，文件在 11381120 下。
直接下记录页拿不到 57 MB 的 7z，会拿到 HTML——所以这里写死文件端点。

用法：
    python fetch.py --check     # 只校验已有归档 + 统计解包结果（默认，不联网）
    python fetch.py --download  # 下载到 data/raw/ 并校验
    python fetch.py --unpack    # 解包到 data/interim/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URL = "https://zenodo.org/api/records/11381120/files/tire_defects_datasets.7z/content"
LANDING = "https://zenodo.org/records/11375446"
SHA256 = "c7c4cadcfb38a75430c6f33708c0404fa701771da2d914c2b4d00f3d8d85af3b"
SIZE = 57_280_630
ARCHIVE = ROOT / "data" / "raw" / "tire_defects_datasets.7z"
INTERIM = ROOT / "data" / "interim"
LICENSE = "CC BY 4.0（可商用，需署名：上海大学网络控制中心 / 百度 AI Studio 数据集 215731）"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dest: Path = ARCHIVE) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256(dest) == SHA256:
        print(f"已存在且哈希正确，跳过下载：{dest}")
        return dest
    print(f"下载 {URL}")
    urllib.request.urlretrieve(URL, dest)
    got = sha256(dest)
    if got != SHA256:
        raise SystemExit(f"sha256 不匹配：{got} != {SHA256}")
    print(f"OK {dest} {dest.stat().st_size} bytes")
    return dest


def unpack(archive: Path = ARCHIVE, dest: Path = INTERIM) -> None:
    if not archive.exists():
        raise SystemExit(f"{archive} 不存在，先跑 --download")
    got = sha256(archive)
    if got != SHA256:
        raise SystemExit(f"归档哈希不对：{got}")
    dest.mkdir(parents=True, exist_ok=True)
    # 归档内部已经是 {split}/{images,labels} 结构，直接平铺出来
    subprocess.run(["7z", "x", "-y", f"-o{dest}", str(archive)],
                   check=True, stdout=subprocess.DEVNULL)
    print(f"解包到 {dest}")


def check() -> dict:
    """校验归档并统计解包结果；返回可直接写进报告的 dict。"""
    from dataset import audit  # 延迟导入：--download 时不需要 torch

    info: dict = {"url": URL, "landing": LANDING, "license": LICENSE,
                  "archive": str(ARCHIVE.relative_to(ROOT)), "sha256_expected": SHA256}
    if ARCHIVE.exists():
        got = sha256(ARCHIVE)
        info.update({"sha256": got, "bytes": ARCHIVE.stat().st_size,
                     "sha256_ok": got == SHA256})
        print(f"归档 {ARCHIVE.name}: {info['bytes']} bytes  sha256 {got[:16]}… "
              f"{'OK' if info['sha256_ok'] else 'MISMATCH'}")
    else:
        info.update({"sha256": None, "bytes": None, "sha256_ok": False})
        print(f"归档不存在：{ARCHIVE}")

    if (INTERIM / "train" / "images").is_dir():
        a = audit(INTERIM)
        info["splits"] = a
        for split, s in a.items():
            print(f"  {split:5s} images {s['images']:4d}  labels {s['labels']:4d}  "
                  f"孤立 label {len(s['orphan_labels'])}  {s['orphan_labels']}")
    else:
        info["splits"] = None
        print(f"未解包：{INTERIM}")
    return info


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="只校验与统计（默认行为）")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--unpack", action="store_true")
    ap.add_argument("--json", action="store_true", help="把结果打到 stdout 的 JSON")
    args = ap.parse_args(argv)
    if args.download:
        download()
    if args.unpack:
        unpack()
    info = check()
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=1))
    return 0 if info["sha256_ok"] or not args.download else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
