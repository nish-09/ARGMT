#!/usr/bin/env python3
"""
Reliable multi-stream HTTP downloader for HuggingFace models into data/model_cache/.
Avoids hf_xet stalls on Windows and verifies SHA-256 against X-Linked-ETag.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
from huggingface_hub import HfApi, hf_hub_download


def download_model(repo_id: str, out_dir: pathlib.Path, workers: int = 6) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    files = api.list_repo_files(repo_id)

    weight_files = []
    for fn in files:
        if fn.endswith(".safetensors"):
            weight_files.append(fn)
        else:
            hf_hub_download(repo_id, fn, local_dir=str(out_dir))
            print(f"[small] {fn}", flush=True)

    for fn in weight_files:
        url = f"https://huggingface.co/{repo_id}/resolve/main/{fn}"
        with httpx.Client(follow_redirects=False, timeout=30.0) as c:
            r = c.head(url)
            cdn_url = r.headers["location"]
            total_size = int(r.headers["x-linked-size"])
            expected_sha = r.headers["x-linked-etag"].strip('"')

        out_path = out_dir / fn
        if out_path.exists() and out_path.stat().st_size == total_size:
            print(f"[skip] {fn} already complete ({total_size} bytes)", flush=True)
        else:
            print(f"[download] {fn}: {total_size/1e6:.1f} MB ({workers} streams)", flush=True)
            with out_path.open("wb") as f:
                f.truncate(total_size)

            chunk_sz = (total_size + workers - 1) // workers
            ranges = [
                (w * chunk_sz, min(total_size - 1, (w + 1) * chunk_sz - 1))
                for w in range(workers)
                if w * chunk_sz < total_size
            ]
            lock = threading.Lock()
            done = [0]
            t0 = time.perf_counter()

            def fetch(s: int, e: int) -> None:
                cur = s
                while cur <= e:
                    try:
                        with httpx.Client(timeout=60.0) as c:
                            with c.stream("GET", cdn_url, headers={"Range": f"bytes={cur}-{e}"}) as resp:
                                resp.raise_for_status()
                                with out_path.open("r+b") as f:
                                    f.seek(cur)
                                    for blk in resp.iter_bytes(chunk_size=1024 * 512):
                                        f.write(blk)
                                        cur += len(blk)
                                        with lock:
                                            done[0] += len(blk)
                    except Exception as exc:
                        print(f"  retry {fn}@{cur}: {exc}", flush=True)
                        time.sleep(2)

            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(fetch, s, e) for s, e in ranges]
                while any(not fu.done() for fu in futs):
                    time.sleep(20)
                    el = time.perf_counter() - t0
                    print(
                        f"  {fn}: {done[0]/1e6:.1f} / {total_size/1e6:.1f} MB "
                        f"({done[0]/1e6/max(el, 0.1):.2f} MB/s)",
                        flush=True,
                    )
                for fu in futs:
                    fu.result()

        h = hashlib.sha256()
        with out_path.open("rb") as f:
            while b := f.read(8 * 1024 * 1024):
                h.update(b)
        got = h.hexdigest()
        assert got == expected_sha, f"SHA mismatch for {fn}: {got} != {expected_sha}"
        print(f"[verified] {fn} SHA256 OK!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    out = (
        pathlib.Path(args.out_dir)
        if args.out_dir
        else pathlib.Path("data/model_cache") / args.repo_id.split("/")[-1]
    )
    download_model(args.repo_id, out, workers=args.workers)


if __name__ == "__main__":
    main()
