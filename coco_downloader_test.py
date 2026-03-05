"""
Download a small sample of COCO val2017 images using FiftyOne.
Images are saved into the folder defined by IMAGE_FOLDER in config.py.

Usage:
    python download_coco_val_sample.py
    python download_coco_val_sample.py --num-images 50
"""

import argparse
import shutil
from pathlib import Path

import fiftyone as fo
import fiftyone.zoo as foz

import config

IMAGE_FOLDER = "images/"
DEFAULT_NUM_IMAGES = 100


def download_coco_val_sample(num_images: int, dest_folder: str) -> None:
    dest = Path(dest_folder)
    dest.mkdir(parents=True, exist_ok=True)

    print(f"[COCO] Downloading {num_images} images from COCO val2017 via FiftyOne...")

    dataset = foz.load_zoo_dataset(
        "coco-2017",
        split="validation",
        max_samples=num_images,
        only_matching=True,
        label_types=[],        # no labels — images only
        shuffle=True,          # random sample rather than first N
    )

    print(f"[COCO] Downloaded {len(dataset)} samples. Copying to '{dest_folder}'...")

    copied = 0
    for sample in dataset:
        src = Path(sample.filepath)
        if not src.exists():
            print(f"  [WARN] Missing file: {src}")
            continue
        dst = dest / src.name
        if dst.exists():
            print(f"  [SKIP] Already exists: {dst.name}")
        else:
            shutil.copy2(src, dst)
            copied += 1

    # Clean up the temporary fiftyone dataset
    dataset.delete()

    print(f"\n[COCO] Done. {copied} image(s) copied to '{dest_folder}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download a COCO val2017 sample into IMAGE_FOLDER."
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=DEFAULT_NUM_IMAGES,
        help=f"Number of images to download (default: {DEFAULT_NUM_IMAGES})",
    )
    args = parser.parse_args()

    download_coco_val_sample(
        num_images=args.num_images,
        dest_folder=IMAGE_FOLDER,
    )