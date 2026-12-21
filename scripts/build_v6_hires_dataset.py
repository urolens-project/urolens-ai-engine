"""
scripts/build_v6_hires_dataset.py
----------------------------------
Build the portable v6 native-resolution dataset combining:

  1. UroLens-5-hires (train/valid/test copied intact so valid/test remain
     100% comparable to v5-neg's 0.809 mAP@50 benchmark).
  2. OpenUrine (39 -> 10 class mapping, SHA-256 + 64-bit dHash duplicate
     guard against hires valid/test, deterministic 80/20 split into train
     and `openurine_test` for SO4 cross-dataset evaluation).
  3. COCO non-slide negatives from gate-cls/train/not_slide (empty label
     files so the detector stays silent on non-microscope images).

Usage:
    python scripts/build_v6_hires_dataset.py \
        --hires C:/Users/Harley/UroLens/UroLens-5-hires \
        --openurine-zip C:/Users/Harley/Downloads/OpenUrine.zip \
        --negatives C:/Users/Harley/UroLens/gate-cls/train/not_slide \
        --dst C:/Users/Harley/UroLens/UroLens-6-hires-openurine \
        --zip-out C:/Users/Harley/UroLens/UroLens-6-hires-openurine.zip
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import random
import shutil
import zipfile
from pathlib import Path
from typing import Any

import yaml

try:
    from PIL import Image
except ImportError:
    Image = None

IMAGE_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp"})

UROLENS_CLASSES: tuple[str, ...] = (
    "bacteria",
    "crystals",
    "epithelial-cells",
    "erythrocytes",
    "leukocytes",
    "mucus-threads",
    "sperm-cells",
    "trichomonas-vaginalis",
    "urinary-casts",
    "yeast",
)

# OpenUrine 39-class indices -> UroLens 10-class indices.
# Unlisted indices are intentionally dropped (amorphous, artifact, eggs,
# fat droplets, fungal hyphae, oval fat bodies, RBC/WBC clumps, atypical cells).
OPENURINE_TO_UROLENS: dict[int, int] = {
    3: 0,   # Bacteria -> bacteria
    0: 1,   # Ammonium Biurat -> crystals
    4: 1,   # Bilirubin -> crystals
    5: 1,   # Calcium Carbonate -> crystals
    6: 1,   # Calcium Oxalate -> crystals
    7: 1,   # Calcium Phosphate -> crystals
    8: 1,   # Cholesterol -> crystals
    9: 1,   # Cystine -> crystals
    17: 1,  # Hippuric Acid -> crystals
    19: 1,  # Leucine -> crystals
    32: 1,  # Triple Phosphate -> crystals
    33: 1,  # Tyrosine crystal -> crystals
    34: 1,  # Uric Acid -> crystals
    11: 2,  # Epithelial Cell -Renal- -> epithelial-cells
    12: 2,  # Epithelial Cell -Squamous- -> epithelial-cells
    13: 2,  # Epithelial Cell -Transitional- -> epithelial-cells
    25: 3,  # RBC -> erythrocytes
    35: 4,  # WBC -> leukocytes
    22: 5,  # Mucus -> mucus-threads
    29: 6,  # Sperm -> sperm-cells
    31: 7,  # Trichomonas vaginalis -> trichomonas-vaginalis
    16: 8,  # Granular Cast -> urinary-casts
    18: 8,  # Hyaline Cast -> urinary-casts
    20: 8,  # Lipid Cast -> urinary-casts
    21: 8,  # Mixed Cell Cast -> urinary-casts
    23: 8,  # Muddy Brown Cast -> urinary-casts
    26: 8,  # RBC Cast -> urinary-casts
    37: 8,  # Waxy Cast -> urinary-casts
    38: 9,  # Yeast -> yeast
}

SPLITS: tuple[str, ...] = ("train", "valid", "test")


def _list_images(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dhash_bytes(data: bytes, hash_size: int = 8) -> int | None:
    """Compute a 64-bit difference hash from raw image bytes using PIL."""
    if Image is None:
        return None
    with Image.open(io.BytesIO(data)) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        pixels = list(gray.get_flattened_data())
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | int(pixels[offset + col] < pixels[offset + col + 1])
    return bits


def remap_openurine_label(raw_text: str) -> tuple[list[str], collections.Counter[int]]:
    """
    Remap OpenUrine 39-class YOLO box lines to UroLens 10-class lines.

    Raises ValueError if a non-empty line is not a 5-column YOLO detection box.
    """
    out_lines: list[str] = []
    counts: collections.Counter[int] = collections.Counter()
    for line_no, raw in enumerate(raw_text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(
                f"Expected 5-column YOLO box on line {line_no}, got {len(parts)} columns: {line!r}"
            )
        src_cls = int(parts[0])
        dst_cls = OPENURINE_TO_UROLENS.get(src_cls)
        if dst_cls is None:
            continue
        out_lines.append(f"{dst_cls} {' '.join(parts[1:])}")
        counts[dst_cls] += 1
    return out_lines, counts


def _count_label_boxes(label_path: Path) -> collections.Counter[int]:
    counts: collections.Counter[int] = collections.Counter()
    if not label_path.exists():
        return counts
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        cls_id = int(line.split()[0])
        counts[cls_id] += 1
    return counts


def _class_count_dict(counts: collections.Counter[int]) -> dict[str, int]:
    return {name: int(counts.get(i, 0)) for i, name in enumerate(UROLENS_CLASSES)}


def _write_yaml(path: Path, test_rel: str) -> None:
    payload: dict[str, Any] = {
        "path": ".",
        "train": "train/images",
        "val": "valid/images",
        "test": test_rel,
        "nc": len(UROLENS_CLASSES),
        "names": list(UROLENS_CLASSES),
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _zip_directory(src_dir: Path, zip_path: Path) -> None:
    """Create a ZIP_STORED archive for fast packaging and Colab extraction."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for file_path in sorted(src_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(src_dir).as_posix())


def build_v6_dataset(
    hires_dir: Path,
    openurine_zip: Path,
    negatives_dir: Path,
    dst_dir: Path,
    openurine_holdout: float = 0.2,
    neg_count: int = 1000,
    seed: int = 0,
    zip_out: Path | None = None,
) -> dict[str, Any]:
    """Build UroLens v6 dataset directory and optional ZIP_STORED archive."""
    hires_dir = hires_dir.resolve()
    openurine_zip = openurine_zip.resolve()
    negatives_dir = negatives_dir.resolve()
    dst_dir = dst_dir.resolve()

    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    for split in (*SPLITS, "openurine_test"):
        (dst_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (dst_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    # 1. Copy UroLens-5-hires splits intact; index valid/test hashes for leak check.
    hires_counts: dict[str, int] = {}
    train_boxes_before: collections.Counter[int] = collections.Counter()
    heldout_sha256: set[str] = set()
    heldout_dhash: set[int] = set()

    for split in SPLITS:
        images = _list_images(hires_dir / split / "images")
        hires_counts[split] = len(images)
        for img_path in images:
            shutil.copy2(img_path, dst_dir / split / "images" / img_path.name)
            lbl_src = hires_dir / split / "labels" / f"{img_path.stem}.txt"
            lbl_dst = dst_dir / split / "labels" / f"{img_path.stem}.txt"
            if lbl_src.exists():
                shutil.copy2(lbl_src, lbl_dst)
            else:
                lbl_dst.write_text("", encoding="utf-8")

            if split == "train":
                train_boxes_before.update(_count_label_boxes(lbl_src))
            else:
                raw = img_path.read_bytes()
                heldout_sha256.add(_sha256_bytes(raw))
                dh = _dhash_bytes(raw)
                if dh is not None:
                    heldout_dhash.add(dh)

    # 2. Extract, remap, deduplicate, and split OpenUrine from zip.
    ou_records: list[tuple[str, str, list[str], collections.Counter[int]]] = []
    ou_skipped_empty = 0
    ou_skipped_dup = 0
    ou_skipped_missing_label = 0

    with zipfile.ZipFile(openurine_zip, "r") as zf:
        img_entries: dict[str, zipfile.ZipInfo] = {}
        lbl_entries: dict[str, zipfile.ZipInfo] = {}
        for info in zf.infolist():
            if info.is_dir():
                continue
            p = Path(info.filename)
            suffix = p.suffix.lower()
            if suffix in IMAGE_SUFFIXES:
                img_entries[p.stem] = info
            elif suffix == ".txt":
                lbl_entries[p.stem] = info

        for stem in sorted(img_entries):
            lbl_info = lbl_entries.get(stem)
            if lbl_info is None:
                ou_skipped_missing_label += 1
                continue

            raw_label = zf.read(lbl_info).decode("utf-8")
            remapped_lines, counts = remap_openurine_label(raw_label)
            if not remapped_lines:
                ou_skipped_empty += 1
                continue

            img_info = img_entries[stem]
            raw_img = zf.read(img_info)
            sha = _sha256_bytes(raw_img)
            dh = _dhash_bytes(raw_img)
            if sha in heldout_sha256 or (dh is not None and dh in heldout_dhash):
                ou_skipped_dup += 1
                continue

            ou_records.append((img_info.filename, Path(img_info.filename).name, remapped_lines, counts))

        rng = random.Random(seed)
        rng.shuffle(ou_records)
        holdout_n = int(round(len(ou_records) * openurine_holdout))
        ou_test_records = ou_records[:holdout_n]
        ou_train_records = ou_records[holdout_n:]

        train_boxes_after = train_boxes_before.copy()
        ou_train_boxes: collections.Counter[int] = collections.Counter()
        ou_test_boxes: collections.Counter[int] = collections.Counter()

        for split_name, records, box_counter in (
            ("train", ou_train_records, ou_train_boxes),
            ("openurine_test", ou_test_records, ou_test_boxes),
        ):
            for entry_name, base_name, remapped_lines, counts in records:
                prefixed_name = f"openurine_{base_name}"
                prefixed_stem = Path(prefixed_name).stem
                img_bytes = zf.read(entry_name)
                (dst_dir / split_name / "images" / prefixed_name).write_bytes(img_bytes)
                (dst_dir / split_name / "labels" / f"{prefixed_stem}.txt").write_text(
                    "\n".join(remapped_lines) + "\n", encoding="utf-8"
                )
                box_counter.update(counts)
                if split_name == "train":
                    train_boxes_after.update(counts)

    # 3. Sample COCO non-slide negatives into train split with empty label files.
    neg_pool = _list_images(negatives_dir)
    if neg_count > len(neg_pool):
        raise ValueError(f"Requested {neg_count} negatives but only {len(neg_pool)} available")
    chosen_negs = sorted(random.Random(seed).sample(neg_pool, neg_count))
    for src in chosen_negs:
        neg_name = f"neg_{src.name}"
        neg_stem = Path(neg_name).stem
        shutil.copy2(src, dst_dir / "train" / "images" / neg_name)
        (dst_dir / "train" / "labels" / f"{neg_stem}.txt").write_text("", encoding="utf-8")

    # 4. Write portable YAML files and split manifest.
    _write_yaml(dst_dir / "data.yaml", test_rel="test/images")
    _write_yaml(dst_dir / "openurine_so4.yaml", test_rel="openurine_test/images")

    hires_manifest_path = hires_dir / "split_manifest.json"
    source_images: int | None = None
    if hires_manifest_path.exists():
        hires_manifest = json.loads(hires_manifest_path.read_text(encoding="utf-8"))
        source_images = hires_manifest.get("source_images")

    total_train = hires_counts["train"] + len(ou_train_records) + len(chosen_negs)
    manifest: dict[str, Any] = {
        "kept_images": total_train + hires_counts["valid"] + hires_counts["test"] + len(ou_test_records),
        "source_images": source_images,
        "seed": seed,
        "hires_counts": hires_counts,
        "openurine_holdout_ratio": openurine_holdout,
        "openurine_train": len(ou_train_records),
        "openurine_test": len(ou_test_records),
        "openurine_skipped_empty": ou_skipped_empty,
        "openurine_skipped_dup": ou_skipped_dup,
        "openurine_skipped_missing_label": ou_skipped_missing_label,
        "negatives_count": len(chosen_negs),
        "train_total": total_train,
        "dhash_enabled": Image is not None,
        "train_boxes_before_openurine": _class_count_dict(train_boxes_before),
        "train_boxes_after_openurine": _class_count_dict(train_boxes_after),
        "openurine_train_boxes": _class_count_dict(ou_train_boxes),
        "openurine_test_boxes": _class_count_dict(ou_test_boxes),
    }
    (dst_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    if zip_out is not None:
        _zip_directory(dst_dir, zip_out.resolve())
        manifest["zip_out"] = zip_out.resolve().as_posix()
        manifest["zip_size_gb"] = round(zip_out.stat().st_size / (1024**3), 3)

    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build portable v6 native-res + OpenUrine + negatives dataset.")
    ap.add_argument("--hires", type=Path, required=True)
    ap.add_argument("--openurine-zip", type=Path, required=True)
    ap.add_argument("--negatives", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--openurine-holdout", type=float, default=0.2)
    ap.add_argument("--neg-count", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zip-out", type=Path, default=None)
    args = ap.parse_args()

    manifest = build_v6_dataset(
        hires_dir=args.hires,
        openurine_zip=args.openurine_zip,
        negatives_dir=args.negatives,
        dst_dir=args.dst,
        openurine_holdout=args.openurine_holdout,
        neg_count=args.neg_count,
        seed=args.seed,
        zip_out=args.zip_out,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
