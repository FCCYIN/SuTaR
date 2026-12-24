"""Download the pinned UniVTAC HDF5 episodes."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from method.common.data import (
    FIRST,
    LAST,
    REPO,
    REVISION,
    TASKS,
    locked,
    require_same,
    save_json,
    sha256,
)
from method.common.files import read_json


def get_json(url):
    import requests

    for attempt in range(5):
        try:
            response = requests.get(url, timeout=(20, 120))
            response.raise_for_status()
            return response.json(), response.links.get("next", {}).get("url")
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(min(30, 2 ** (attempt + 1)))


def plan(task):
    official = TASKS[task][0]
    prefix = f"isaac45/{official}"
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/{prefix}/hdf5?limit=100"
    entries = {}
    while url:
        page, url = get_json(url)
        entries.update({entry["path"]: entry for entry in page if entry["type"] == "file"})
    files = []
    for number in range(FIRST, LAST + 1):
        path = f"{prefix}/hdf5/{number}.hdf5"
        digest = entries[path].get("lfs", {}).get("oid", "")
        if len(digest) != 64:
            raise ValueError(f"Missing SHA256: {path}")
        files.append({"id": number, "path": path, "size": entries[path]["size"], "sha256": digest})
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{prefix}/metadata.json"
    metadata, _ = get_json(url)
    for item in files:
        row = metadata[str(item["id"])]
        if row.get("result") != "success":
            raise ValueError(f"Episode is not marked successful: {item['path']}")
        item["seed"] = row["seed"]
    manifest = {
        "repo": REPO,
        "revision": REVISION,
        "task": task,
        "official_task": official,
        "first": FIRST,
        "last": LAST,
        "files": files,
    }
    return manifest, metadata


def fetch(root, item):
    destination = root / "hdf5" / f"{item['id']}.hdf5"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != item["size"] or sha256(destination) != item["sha256"]:
            raise ValueError(f"Existing file failed validation: {destination}")
        print(f"VERIFIED {destination.name}", flush=True)
        return
    partial = destination.with_suffix(".hdf5.part")
    if partial.exists() and partial.stat().st_size > item["size"]:
        raise ValueError(f"Oversized partial download: {partial}")
    for attempt in range(5):
        if not partial.exists() or partial.stat().st_size < item["size"]:
            url = (
                f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/"
                f"{quote(item['path'], safe='/')}?download=true&attempt={time.time_ns()}"
            )
            result = subprocess.run(
                [
                    "curl", "--fail", "--location", "--silent", "--show-error",
                    "--connect-timeout", "30", "--max-time", "3600",
                    "--speed-limit", "1024", "--speed-time", "180",
                    "--continue-at", "-", "--output", str(partial), url,
                ],
                check=False,
            )
            if result.returncode:
                print(f"RETRY {destination.name}: {result.returncode}", flush=True)
                time.sleep(min(60, 5 * (attempt + 1)))
                continue
        if partial.stat().st_size == item["size"] and sha256(partial) == item["sha256"]:
            partial.replace(destination)
            print(f"DOWNLOADED {destination.name}", flush=True)
            return
        raise ValueError(f"Download integrity failure: {partial}")
    raise RuntimeError(f"Download interrupted: {partial}")


def pending_bytes(root, files):
    total = 0
    for item in files:
        if (root / "hdf5" / f"{item['id']}.hdf5").exists():
            continue
        partial = root / "hdf5" / f"{item['id']}.hdf5.part"
        total += max(0, item["size"] - partial.stat().st_size) if partial.exists() else item["size"]
    return total


def download_task(output, task, workers):
    root = Path(output) / task
    with locked(root / ".download.lock"):
        path = root / "download_manifest.json"
        if path.exists():
            manifest = read_json(path)
            keys = ("repo", "revision", "task", "first", "last")
            if tuple(manifest[key] for key in keys) != (REPO, REVISION, task, FIRST, LAST):
                raise ValueError(f"Existing download differs: {path}")
        else:
            manifest, metadata = plan(task)
            require_same(root / "source_metadata.json", metadata)
            save_json(path, manifest)
        files = manifest["files"]
        total = sum(item["size"] for item in files)
        print(f"{task}: {len(files)} episodes, {total / 2**30:.2f} GiB", flush=True)
        root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(root).free < pending_bytes(root, files) + 5 * 2**30:
            raise RuntimeError(f"Not enough disk space for {task}")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fetch, root, item) for item in files]
            for future in as_completed(futures):
                future.result()
        save_json(
            root / "download_complete.json",
            {"revision": REVISION, "episodes": len(files), "bytes": total, "sha256_verified": True},
        )


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/hdf5")
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Use at least one worker")
    args.output = args.output.expanduser().resolve()
    return args


def main(argv=None):
    args = arguments(argv)
    for task in args.tasks:
        download_task(args.output, task, args.workers)


if __name__ == "__main__":
    main()
