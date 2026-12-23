
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

from huggingface_hub import HfApi, hf_hub_download


ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "data.json"


def load_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_PATH}"
        )

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path: Path, default):
    if not path.exists():
        return default

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def get_revision(config, api):
    repo_id = config["repo_id"]

    lock_path = ROOT / "data" / "raw" / "tejhq" / "revision_lock.json"
    lock = load_json(lock_path, {})

    configured_revision = config.get("revision")

    if configured_revision:
        return configured_revision

    if lock.get("revision"):
        print("Using previously locked revision:")
        print(lock["revision"])
        return lock["revision"]

    info = api.dataset_info(repo_id)
    revision = info.sha

    if not revision:
        raise RuntimeError("Could not resolve repository revision.")

    save_json(lock_path, {
        "repo_id": repo_id,
        "revision": revision,
        "locked_at": datetime.now(timezone.utc).isoformat()
    })

    print("Locked repository revision:")
    print(revision)

    return revision


def expand_patterns(config):
    patterns = []

    for pattern in config.get("year_patterns", []):
        for year in config.get("years", []):
            patterns.append(pattern.format(year=year))

    patterns.extend(config.get("static_patterns", []))

    return patterns


def get_inventory(api, config, revision):
    files = api.list_repo_files(
        repo_id=config["repo_id"],
        repo_type=config.get("repo_type", "dataset"),
        revision=revision
    )

    patterns = expand_patterns(config)
    selected = []

    from fnmatch import fnmatch

    for file_name in files:
        if any(fnmatch(file_name, pattern) for pattern in patterns):
            selected.append(file_name)

    return sorted(set(selected))


def list_files(config, api, revision):
    files = get_inventory(api, config, revision)

    report_dir = ROOT / config.get("report_dir", "reports/day1")
    report_dir.mkdir(parents=True, exist_ok=True)

    inventory_path = report_dir / "inventory.json"

    save_json(inventory_path, {
        "repo_id": config["repo_id"],
        "revision": revision,
        "file_count": len(files),
        "files": files
    })

    print(f"\nMatching files: {len(files)}")

    for name in files:
        print(name)

    print(f"\nInventory saved to: {inventory_path}")

    if not files:
        print("WARNING: No files matched the configured patterns.")


def download_files(config, api, revision):
    files = get_inventory(api, config, revision)

    raw_dir = ROOT / config.get("raw_dir", "data/raw/tejhq")
    raw_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = raw_dir / "download_manifest.json"
    manifest = load_json(manifest_path, {})

    for index, file_name in enumerate(files, start=1):
        local_path = raw_dir / file_name
        local_path.parent.mkdir(parents=True, exist_ok=True)

        previous = manifest.get(file_name, {})

        if local_path.exists() and previous.get("sha256"):
            current_hash = sha256_of(local_path)

            if current_hash == previous["sha256"]:
                print(f"[{index}/{len(files)}] Already verified: {file_name}")
                continue

        print(f"[{index}/{len(files)}] Downloading: {file_name}")

        cached_path = hf_hub_download(
            repo_id=config["repo_id"],
            filename=file_name,
            repo_type=config.get("repo_type", "dataset"),
            revision=revision
        )

        source_path = Path(cached_path)

        # Copy from the Hugging Face cache into our project directory.
        import shutil
        shutil.copy2(source_path, local_path)

        file_hash = sha256_of(local_path)
        file_size = local_path.stat().st_size

        manifest[file_name] = {
            "sha256": file_hash,
            "size_bytes": file_size,
            "revision": revision,
            "downloaded_at": datetime.now(timezone.utc).isoformat()
        }

        save_json(manifest_path, manifest)

        print(f"Saved: {local_path}")
        print(f"Size: {file_size:,} bytes")

    print("\nDownload process completed.")
    print(f"Manifest: {manifest_path}")


def verify_local(config):
    raw_dir = ROOT / config.get("raw_dir", "data/raw/tejhq")
    manifest_path = raw_dir / "download_manifest.json"

    manifest = load_json(manifest_path, {})

    if not manifest:
        print("No download manifest found.")
        return False

    failures = 0

    for file_name, details in manifest.items():
        path = raw_dir / file_name

        if not path.exists():
            print(f"MISSING: {file_name}")
            failures += 1
            continue

        actual_size = path.stat().st_size
        actual_hash = sha256_of(path)

        if actual_size != details["size_bytes"]:
            print(f"SIZE MISMATCH: {file_name}")
            failures += 1
        elif actual_hash != details["sha256"]:
            print(f"CHECKSUM MISMATCH: {file_name}")
            failures += 1
        else:
            print(f"OK: {file_name}")

    print(f"\nVerification complete. Failures: {failures}")
    return failures == 0


def main():
    parser = argparse.ArgumentParser(
        description="FinTrust TejHQ dataset downloader"
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true")
    group.add_argument("--download", action="store_true")
    group.add_argument("--verify", action="store_true")

    args = parser.parse_args()

    config = load_config()

    if args.verify:
        success = verify_local(config)
        sys.exit(0 if success else 1)

    api = HfApi()
    revision = get_revision(config, api)

    if args.list:
        list_files(config, api, revision)

    elif args.download:
        download_files(config, api, revision)


if __name__ == "__main__":
    main()
