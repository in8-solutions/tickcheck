#!/usr/bin/env python3
"""Verify that annotations (from git) have matching local images populated."""

import argparse
import json
import sys
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def verify_chunk(chunk_dir: Path) -> dict:
    ann_file = chunk_dir / "annotations.json"
    images_dir = chunk_dir / "images"

    result = {
        "chunk": chunk_dir.name,
        "annotations": 0,
        "images_on_disk": 0,
        "missing_images": [],
        "orphan_images": [],
        "ok": True,
    }

    if not ann_file.exists():
        result["ok"] = False
        result["error"] = "missing annotations.json"
        return result

    with open(ann_file) as f:
        coco = json.load(f)

    expected_names = {img["file_name"] for img in coco.get("images", [])}
    result["annotations"] = len(expected_names)

    if images_dir.exists():
        on_disk = {
            p.name
            for p in images_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith(".")
        }
    else:
        on_disk = set()

    result["images_on_disk"] = len(on_disk)
    result["missing_images"] = sorted(expected_names - on_disk)
    result["orphan_images"] = sorted(on_disk - expected_names)

    if result["missing_images"]:
        result["ok"] = False

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify training data is populated locally")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="Data directory containing chunk_* folders",
    )
    parser.add_argument(
        "--max-chunk",
        type=int,
        default=7,
        help="Highest chunk number to check",
    )
    args = parser.parse_args()

    if not args.data_dir.exists():
        print(f"Data directory not found: {args.data_dir}")
        return 1

    chunk_dirs = sorted(
        d for d in args.data_dir.glob("chunk_*") if d.is_dir()
    )
    if args.max_chunk:
        chunk_dirs = [
            d for d in chunk_dirs
            if int(d.name.split("_")[1]) <= args.max_chunk
        ]

    if not chunk_dirs:
        print(f"No chunk directories found under {args.data_dir}")
        return 1

    print(f"Checking {len(chunk_dirs)} chunks under {args.data_dir}\n")

    total_missing = 0
    total_images = 0
    for chunk_dir in chunk_dirs:
        result = verify_chunk(chunk_dir)
        status = "OK" if result["ok"] else "INCOMPLETE"
        print(
            f"  {result['chunk']}: {status} — "
            f"{result['images_on_disk']}/{result['annotations']} images on disk"
        )
        if result.get("error"):
            print(f"    error: {result['error']}")
        if result["missing_images"]:
            preview = ", ".join(result["missing_images"][:3])
            extra = len(result["missing_images"]) - 3
            suffix = f" (+{extra} more)" if extra > 0 else ""
            print(f"    missing: {preview}{suffix}")
            total_missing += len(result["missing_images"])
        total_images += result["images_on_disk"]

    print()
    if total_missing:
        print(f"INCOMPLETE: {total_missing} annotated images not populated locally.")
        print("Run: ./scripts/populate_workspace.sh <image-source>")
        return 1

    print(f"READY: {total_images} training images populated across {len(chunk_dirs)} chunks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
