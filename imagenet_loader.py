""" ImageNet-A Dataset Loader
==============================
Downloads ImageNet-A (natural adversarial examples) and builds the
data_dict structure expected by the rest of the pipeline.

ImageNet-A (Hendrycks et al., 2021) contains 7,500 images across 200
ImageNet classes that reliably fool ImageNet-trained models including
CLIP ViT-B/32. Unlike clean COCO images, ImageNet-A exposes systematic
failure modes — making it the right dataset for interpretability analysis.

Paper: https://arxiv.org/abs/1907.07174
Download: https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar

data_dict structure (matches coco_downloader.py exactly):
    {
        sample_id (str): {
            "image_path": str,
            "captions": [str],           # CLIP-style prompt from GT label
            "detections": [              # one entry = ground truth class
                {"label": str, "bounding_box": None, "confidence": None}
            ],
            "segmentations": [],
            "metadata": {"width": int, "height": int},
            "ground_truth_label": str,   # ImageNet class name
            "ground_truth_synset": str,  # WordNet synset ID e.g. n01440764
        }
    }

Failure definition (replaces confidence threshold heuristic):
    is_failure = GT label not in CLIP top-5 predictions
"""

from __future__ import annotations

import logging
import os
import pickle
import random
import shutil
import tarfile
import urllib.request
from pathlib import Path

from PIL import Image

import config

logger = logging.getLogger(__name__)

IMAGENET_A_URL = "https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar"
IMAGENET_A_DIR = "imagenet-a"
IMAGES_DIR = getattr(config, "IMAGE_FOLDER", "images/")
METADATA_PATH = "image_metadata.pkl"
SAMPLE_SIZE = getattr(config, "SAMPLE_SIZE", 1000)

# Human-readable labels for ImageNet-A synsets
SYNSET_TO_LABEL: dict[str, str] = {
    "n01498041": "stingray", "n01531178": "goldfinch", "n01534433": "junco",
    "n01558993": "robin", "n01580077": "jay", "n01614925": "bald eagle",
    "n01616318": "vulture", "n01631663": "newt", "n01641577": "bullfrog",
    "n01669191": "box turtle", "n01677366": "lizard", "n01694178": "chameleon",
    "n01698640": "crocodile", "n01735189": "king snake", "n01770081": "horseshoe crab",
    "n01770393": "lobster", "n01774384": "tarantula", "n01774750": "scorpion",
    "n01784675": "centipede", "n01819313": "cockatoo", "n01820546": "lorikeet",
    "n01833805": "hummingbird", "n01843383": "toucan", "n01843906": "duck",
    "n01847000": "goose", "n01855672": "pelican", "n01882714": "koala",
    "n01910747": "jellyfish", "n01914609": "sea anemone", "n01924916": "flatworm",
    "n01944390": "snail", "n01985128": "crayfish", "n01986214": "hermit crab",
    "n02007558": "flamingo", "n02009912": "heron", "n02037110": "oystercatcher",
    "n02051845": "pelican", "n02077923": "sea lion", "n02085620": "chihuahua",
    "n02099601": "golden retriever", "n02106550": "rottweiler",
    "n02106662": "german shepherd", "n02110958": "pug", "n02119022": "red fox",
    "n02123394": "persian cat", "n02127052": "lynx", "n02129165": "lion",
    "n02133161": "bear", "n02137549": "mongoose", "n02165456": "ladybug",
    "n02174001": "rhinoceros beetle", "n02177972": "weevil", "n02190166": "fly",
    "n02206856": "bee", "n02219486": "ant", "n02226429": "grasshopper",
    "n02231487": "stick insect", "n02233338": "cockroach", "n02236044": "mantis",
    "n02259212": "leafhopper", "n02268443": "dragonfly",
    "n02279972": "monarch butterfly", "n02280649": "cabbage butterfly",
    "n02281406": "sulphur butterfly", "n02321529": "sea cucumber",
    "n02364673": "guinea pig", "n02395406": "pig", "n02403003": "ox",
    "n02408429": "bison", "n02410509": "bison", "n02412080": "ram",
    "n02415577": "ibex", "n02417914": "ibex", "n02422699": "impala",
    "n02423022": "gazelle", "n02437312": "arabian camel",
    "n02480495": "orangutan", "n02480855": "gorilla", "n02481823": "chimpanzee",
    "n02483362": "gibbon", "n02486410": "baboon", "n02488291": "macaque",
    "n02497673": "ring-tailed lemur", "n02500267": "indri", "n02526121": "eel",
    "n02607072": "anemone fish", "n02655020": "puffer fish", "n02666196": "abacus",
    "n02672831": "accordion", "n02701002": "ambulance", "n02749479": "assault rifle",
    "n02769748": "backpack", "n02793495": "barn", "n02797295": "barrow",
    "n02802426": "basketball", "n02814860": "beacon", "n02815834": "beaker",
    "n02837789": "bikini", "n02879718": "bow", "n02883205": "bow tie",
    "n02895154": "breastplate", "n02906734": "bucket", "n02948072": "candle",
    "n02951358": "canoe", "n02980441": "castle", "n02992211": "cello",
    "n02999410": "chain", "n03014705": "chest", "n03026506": "chocolate sauce",
    "n03124170": "cornet", "n03272010": "electric guitar",
    "n03345487": "fire truck", "n03372029": "flute", "n03394916": "freight car",
    "n03424325": "garbage truck", "n03450230": "gondola",
    "n03483316": "hand blower", "n03530642": "honeycomb",
    "n03544143": "hourglass", "n03584254": "iron", "n03590841": "jack-o-lantern",
    "n03594945": "jeep", "n03617480": "kimono", "n03666591": "limousine",
    "n03670208": "ocean liner", "n03717622": "manhole cover",
    "n03720891": "maraca", "n03721384": "marimba", "n03724870": "mask",
    "n03775071": "missile", "n03788195": "mosque", "n03804744": "nail",
    "n03837869": "obelisk", "n03840681": "oboe", "n03854065": "organ",
    "n03888257": "parachute", "n03891332": "parking meter",
    "n03903868": "pedestal", "n03930313": "pick", "n03937543": "pier",
    "n03970156": "plunger", "n03976467": "polaroid camera", "n03980874": "pole",
    "n03983396": "pot", "n03992509": "printer", "n04008634": "projectile",
    "n04023962": "punching bag", "n04067472": "reel", "n04070727": "refrigerator",
    "n04099969": "rocking chair", "n04118538": "sewing machine",
    "n04131690": "shovel", "n04133789": "shoe shop", "n04141076": "silo",
    "n04146614": "ski", "n04147183": "ski mask", "n04179913": "sleeping bag",
    "n04208210": "spatula", "n04235860": "streetcar", "n04252077": "streetcar",
    "n04252225": "submarine", "n04254120": "sunglasses", "n04270147": "swab",
    "n04275548": "swing", "n04310018": "tank", "n04317175": "thatched roof",
    "n04344873": "tile roof", "n04347754": "tobacco shop",
    "n04355338": "totem pole", "n04366367": "tractor", "n04376876": "tricycle",
    "n04389033": "typewriter", "n04399382": "teddy bear",
    "n04417672": "vacuum cleaner", "n04418357": "vase", "n04435653": "volleyball",
    "n04442312": "waffle iron", "n04482393": "speedboat", "n04507155": "whistle",
    "n04509417": "wig", "n04532106": "window screen", "n04532670": "window shade",
    "n04540053": "Windsor tie", "n04554684": "wok", "n04562935": "wooden spoon",
    "n04591713": "hay bale", "n04606251": "wreck", "n07583066": "guacamole",
    "n07695742": "pretzel", "n07711569": "mashed potato",
    "n07715103": "cauliflower", "n07716358": "zucchini",
    "n07717410": "acorn squash", "n07718472": "butternut squash",
    "n07720875": "bell pepper", "n07742313": "granny smith apple",
    "n07745940": "strawberry", "n07749582": "lemon", "n07753592": "banana",
    "n07760859": "pomegranate", "n07768694": "pineapple",
    "n09472597": "volcano", "n09835506": "baseball player",
    "n11879895": "rapeseed", "n12057211": "yellow lady slipper",
}

CLIP_PROMPT_TEMPLATE = "a photo of a {label}"


def _download_with_progress(url: str, dest: str) -> None:
    print(f"[ImageNet-A] Downloading from {url} ...")
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(downloaded / total_size * 100, 100)
            mb_done = downloaded // 1_000_000
            mb_total = total_size // 1_000_000
            print(f"\r  {pct:.1f}%  ({mb_done} MB / {mb_total} MB)", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=_progress)
    print()


def download_imagenet_a(dest_dir: str = IMAGENET_A_DIR) -> str:
    """Download and extract ImageNet-A. Returns path to extracted folder."""
    extracted = os.path.join(dest_dir, "imagenet-a")
    if os.path.exists(extracted):
        n = len([d for d in Path(extracted).iterdir() if d.is_dir()])
        if n > 10:
            print(f"[ImageNet-A] Already present ({n} class folders).")
            return extracted

    os.makedirs(dest_dir, exist_ok=True)
    tar_path = os.path.join(dest_dir, "imagenet-a.tar")

    if not os.path.exists(tar_path):
        _download_with_progress(IMAGENET_A_URL, tar_path)

    print(f"[ImageNet-A] Extracting {tar_path} ...")
    with tarfile.open(tar_path, "r:*") as tar:
        tar.extractall(dest_dir)
    print("[ImageNet-A] Extraction complete.")
    return extracted


def extract_data(
    imagenet_a_dir: str | None = None,
    sample_size: int = SAMPLE_SIZE,
    seed: int = 42,
) -> dict:
    """Build data_dict from ImageNet-A. Drop-in replacement for coco_downloader.extract_data().

    Downloads ImageNet-A if not already present. Returns data_dict
    compatible with the full pipeline — same keys and structure as
    coco_downloader.py, plus ground_truth_label and ground_truth_synset.

    Guarantees exactly sample_size images by shuffling and iterating until
    the target is reached, regardless of skip rate.
    """
    random.seed(seed)

    if imagenet_a_dir is None:
        imagenet_a_dir = download_imagenet_a()

    root = Path(imagenet_a_dir)
    if not root.exists():
        raise FileNotFoundError(f"ImageNet-A not found at '{imagenet_a_dir}'.")

    # Collect all (image_path, synset_id) pairs
    all_samples: list[tuple[str, str]] = []
    for synset_dir in sorted(root.iterdir()):
        if not synset_dir.is_dir():
            continue
        synset_id = synset_dir.name
        for img_file in sorted(synset_dir.iterdir()):
            if img_file.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                all_samples.append((str(img_file), synset_id))

    if not all_samples:
        raise FileNotFoundError(
            f"No images found in '{imagenet_a_dir}'. "
            "Check that extraction completed correctly."
        )

    n_classes = len({s for _, s in all_samples})
    print(f"[ImageNet-A] {len(all_samples)} images across {n_classes} classes.")

    if sample_size > len(all_samples):
        print(f"[ImageNet-A] Warning: requested {sample_size} but only {len(all_samples)} available.")
        sample_size = len(all_samples)

    # Shuffle once then iterate in order — guarantees we scan everything
    # without replacement until we hit the target
    shuffled = all_samples[:]
    random.shuffle(shuffled)

    image_data: dict = {}
    n_skipped = 0

    for img_path, synset_id in shuffled:
        if len(image_data) >= sample_size:
            break

        gt_label = SYNSET_TO_LABEL.get(synset_id)
        if gt_label is None:
            logger.warning("Unknown synset '%s' for image '%s' — skipping.", synset_id, img_path)
            n_skipped += 1
            continue

        try:
            with Image.open(img_path) as img:
                width, height = img.size
        except Exception:
            n_skipped += 1
            continue

        sample_id = f"imagenet_a_{len(image_data):05d}"
        image_data[sample_id] = {
            "image_path": img_path,
            "captions": [CLIP_PROMPT_TEMPLATE.format(label=gt_label)],
            "detections": [{
                "label": gt_label,
                "bounding_box": None,
                "confidence": None,
            }],
            "segmentations": [],
            "metadata": {"width": width, "height": height},
            "ground_truth_label": gt_label,
            "ground_truth_synset": synset_id,
        }

    if len(image_data) < sample_size:
        print(
            f"[ImageNet-A] Warning: could only collect {len(image_data)} valid images "
            f"(target={sample_size}, skipped={n_skipped}). "
            f"All {len(all_samples)} source images were exhausted."
        )
    else:
        print(f"[ImageNet-A] ✓ Collected exactly {len(image_data)} images ({n_skipped} skipped).")

    return image_data


def is_clip_failure(
    clip_top_categories: list[str],
    ground_truth_label: str,
    top_k: int = 5,
) -> bool:
    """Return True if CLIP's top-k predictions do not contain the GT label.

    This is the ground-truth-grounded failure definition for ImageNet-A,
    replacing the confidence-threshold heuristic used with COCO.
    Partial string matching handles label synonym variation.
    """
    gt_lower = ground_truth_label.lower()
    for pred in clip_top_categories[:top_k]:
        pred_lower = pred.lower()
        if gt_lower in pred_lower or pred_lower in gt_lower:
            return False
    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download and prepare ImageNet-A.")
    parser.add_argument("--dir", default=IMAGENET_A_DIR)
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    image_data = extract_data(
        imagenet_a_dir=os.path.join(args.dir),
        sample_size=args.sample_size,
        seed=args.seed,
    )

    with open(METADATA_PATH, "wb") as f:
        pickle.dump(image_data, f)
    print(f"[ImageNet-A] Metadata saved to '{METADATA_PATH}'.")

    os.makedirs(IMAGES_DIR, exist_ok=True)
    copied = 0
    for data in image_data.values():
        src = data["image_path"]
        dst = os.path.join(IMAGES_DIR, os.path.basename(src))
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            copied += 1
        data["image_path"] = dst

    with open(METADATA_PATH, "wb") as f:
        pickle.dump(image_data, f)

    print(f"[ImageNet-A] Copied {copied} images to '{IMAGES_DIR}'.")

    # Verify metadata and images/ are in sync — catches stale state early
    meta_fnames = {Path(v["image_path"]).name for v in image_data.values()}
    actual_fnames = {
        p.name for p in Path(IMAGES_DIR).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
    }
    missing_from_disk = meta_fnames - actual_fnames
    extra_on_disk = actual_fnames - meta_fnames
    if missing_from_disk or extra_on_disk:
        print(f"[ImageNet-A] WARNING: metadata/images mismatch detected!")
        if missing_from_disk:
            print(f"  In metadata but missing from images/: {missing_from_disk}")
        if extra_on_disk:
            print(f"  In images/ but not in metadata: {extra_on_disk}")
        print(f"  Fix: rm -rf {IMAGES_DIR} image_metadata.pkl and re-run this script.")
    else:
        print(f"[ImageNet-A] ✓ Metadata and images/ are in sync ({len(meta_fnames)} images).")
    print("[ImageNet-A] Ready. Run: python -m indexing.faiss_clip_indexer")