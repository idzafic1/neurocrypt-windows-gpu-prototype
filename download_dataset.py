"""
NeuroCrypt — Biometric dataset downloader.

Downloads freely-available face/biometric datasets for training:
  - LFW (Labeled Faces in the Wild) — 13K+ face images, ~5.7K identities
  - AT&T/ORL Face Database — 40 people, 10 images each (quick test)

Usage:
    python download_dataset.py --dataset lfw --output-dir datasets/lfw
    python download_dataset.py --dataset att --output-dir datasets/att
    python download_dataset.py --dataset lfw --min-images 10 --output-dir datasets/lfw_10plus
"""

import argparse
import os
import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import List, Tuple
from urllib.request import urlretrieve


def _progress_hook(block_num, block_size, total_size):
    """Progress bar for urllib downloads."""
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100.0, downloaded / total_size * 100.0)
        mb_down = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        print(f"\r  Downloading: {mb_down:.1f}/{mb_total:.1f} MB ({pct:.1f}%)", end="", flush=True)
    else:
        mb_down = downloaded / (1024 * 1024)
        print(f"\r  Downloaded: {mb_down:.1f} MB", end="", flush=True)


def download_lfw(output_dir: Path, min_images: int = 5) -> None:
    """
    Download and prepare Labeled Faces in the Wild (LFW).

    LFW is a standard face recognition benchmark with natural pose/lighting
    variations, making it a good biometric proxy when fingerprint data isn't available.
    Similar to FaceScrub used in the NeuroCrypt paper.

    URL: http://vis-www.cs.umass.edu/lfw/
    """
    url = "http://vis-www.cs.umass.edu/lfw/lfw.tgz"
    output_dir.mkdir(parents=True, exist_ok=True)

    archive_path = output_dir / "lfw.tgz"
    extract_dir = output_dir / "_raw_lfw"

    # Check if already extracted
    final_check = list(output_dir.glob("*/"))
    identity_dirs = [d for d in final_check if d.is_dir() and d.name not in ("_raw_lfw",)]
    if len(identity_dirs) >= 10:
        print(f"[LFW] Dataset already present with {len(identity_dirs)} identities. Skipping download.")
        _print_stats(output_dir, min_images)
        return

    # Download
    if not archive_path.exists():
        print(f"[LFW] Downloading from {url} ...")
        urlretrieve(url, str(archive_path), reporthook=_progress_hook)
        print()
    else:
        print(f"[LFW] Archive already exists: {archive_path}")

    # Extract
    print("[LFW] Extracting archive...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(str(extract_dir))

    # The archive extracts to extract_dir/lfw/person_name/
    raw_root = extract_dir / "lfw"
    if not raw_root.exists():
        # Some mirrors extract differently
        subdirs = list(extract_dir.iterdir())
        if len(subdirs) == 1 and subdirs[0].is_dir():
            raw_root = subdirs[0]

    # Move identity folders to output_dir, filter by min_images
    moved = 0
    skipped = 0
    total_images = 0
    for person_dir in sorted(raw_root.iterdir()):
        if not person_dir.is_dir():
            continue
        images = list(person_dir.glob("*.*"))
        if len(images) < min_images:
            skipped += 1
            continue
        dest = output_dir / person_dir.name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(person_dir), str(dest))
        moved += 1
        total_images += len(images)

    # Cleanup
    shutil.rmtree(extract_dir, ignore_errors=True)
    archive_path.unlink(missing_ok=True)

    print(f"[LFW] Done! {moved} identities with ≥{min_images} images each ({total_images} total images)")
    print(f"[LFW] Skipped {skipped} identities with <{min_images} images")
    print(f"[LFW] Dataset location: {output_dir.resolve()}")
    _print_stats(output_dir, min_images)


def download_att(output_dir: Path) -> None:
    """
    Download AT&T/ORL Face Database.
    40 people, 10 images each (400 total). Great for quick verification runs.

    URL: https://git-disl.github.io/GTDLBench/datasets/att_face_dataset/
    """
    url = "https://git-disl.github.io/GTDLBench/datasets/att_face_dataset/att_faces.zip"
    output_dir.mkdir(parents=True, exist_ok=True)

    archive_path = output_dir / "att_faces.zip"

    final_check = list(output_dir.glob("*/"))
    identity_dirs = [d for d in final_check if d.is_dir()]
    if len(identity_dirs) >= 10:
        print(f"[AT&T] Dataset already present with {len(identity_dirs)} identities. Skipping download.")
        return

    if not archive_path.exists():
        print(f"[AT&T] Downloading from {url} ...")
        urlretrieve(url, str(archive_path), reporthook=_progress_hook)
        print()

    print("[AT&T] Extracting archive...")
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(str(output_dir))

    # Reorganize: the zip may have a sub-folder structure like s1/, s2/, ... s40/
    # or att_faces/s1/, etc. Normalize to output_dir/s01/ ... s40/
    for sub in output_dir.rglob("*"):
        if sub.is_dir() and sub.name.startswith("s") and sub.name[1:].isdigit():
            # Rename to zero-padded for proper sorting
            new_name = f"person_{int(sub.name[1:]):03d}"
            dest = output_dir / new_name
            if dest.exists():
                continue
            shutil.move(str(sub), str(dest))

    archive_path.unlink(missing_ok=True)
    # Clean up empty intermediate dirs
    for d in output_dir.iterdir():
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()

    identity_dirs = [d for d in output_dir.iterdir() if d.is_dir()]
    total_imgs = sum(len(list(d.glob("*.*"))) for d in identity_dirs)
    print(f"[AT&T] Done! {len(identity_dirs)} identities, {total_imgs} images total")
    print(f"[AT&T] Dataset location: {output_dir.resolve()}")


def _print_stats(root: Path, min_images: int):
    """Print dataset statistics."""
    dirs = sorted([d for d in root.iterdir() if d.is_dir() and not d.name.startswith("_")])
    if not dirs:
        print("[Stats] No identity folders found.")
        return

    img_counts = []
    for d in dirs:
        n = len(list(d.rglob("*.*")))
        img_counts.append(n)

    total = sum(img_counts)
    print(f"\n[Stats] Identities: {len(dirs)}")
    print(f"[Stats] Total images: {total}")
    print(f"[Stats] Images/identity: min={min(img_counts)}, max={max(img_counts)}, "
          f"mean={sum(img_counts)/len(img_counts):.1f}")
    print(f"[Stats] Ready for training with: --dataset folder --dataset-root \"{root.resolve()}\"")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download biometric datasets for NeuroCrypt")
    parser.add_argument("--dataset", type=str, default="lfw",
                        choices=["lfw", "att"],
                        help="Dataset to download: 'lfw' (faces, ~173MB) or 'att' (faces, ~3MB)")
    parser.add_argument("--output-dir", type=str, default="datasets/lfw",
                        help="Directory to store the dataset")
    parser.add_argument("--min-images", type=int, default=5,
                        help="Minimum images per identity to include (LFW only)")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)

    if args.dataset == "lfw":
        download_lfw(output_dir, min_images=args.min_images)
    elif args.dataset == "att":
        download_att(output_dir)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")


if __name__ == "__main__":
    main()
