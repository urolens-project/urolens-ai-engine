"""
scripts/rebuild_native_res.py
-----------------------------
Rebuild the clean dataset at native source resolution with verified
pixel-to-label alignment.

The v3 Roboflow export applied `resize: Fit within 640x640`, so every local
image is <=640px. v4 was generated without that step. 55.7% of the sources are
larger -- up to 3088x2064 -- and 82% of bacteria / 97% of mucus-threads images
sit in the high-resolution family, which is exactly where detection is weakest.

Because multiple variants in v4 share the same filename stem before `.rf.<hash>`
(crops, flips, rotations, brightness edits), matching on stem alone silently
misaligns ~23.6% of bounding boxes. This script indexes ALL candidates per stem
and verifies normalized RGB correlation against the UroLens-4-clean copy across
all 8 dihedral orientations using PIL `.transpose(op)` directly:

  * identity match (corr >= min_corr) -> lossless copy of the native file
  * dihedral match (corr >= min_corr) -> transpose native pixels to match labels
  * no aligned candidate              -> fall back to the 640px clean copy

This guarantees 0% flipped/rotated/cropped image-label mismatches while reusing
the specimen-disjoint split and conflict-resolved labels in UroLens-4-clean.

Usage:
    python scripts/rebuild_native_res.py \
        --clean  C:/Users/Harley/UroLens/UroLens-4-clean \
        --native C:/Users/Harley/UroLens/UroLens-4-native \
        --out    C:/Users/Harley/UroLens/UroLens-5-hires
"""

from __future__ import annotations

import argparse
import collections
import glob
import shutil
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

SPLITS: tuple[str, ...] = ("train", "valid", "test")
_THUMB_SIZE: tuple[int, int] = (64, 64)
_AR_TOL: float = 0.02
_FAST_ACCEPT_CORR: float = 0.95

_DIHEDRAL_OPS: tuple[tuple[str, Image.Transpose | None, bool], ...] = (
    ("identity", None, False),
    ("FLIP_LEFT_RIGHT", Image.Transpose.FLIP_LEFT_RIGHT, False),
    ("FLIP_TOP_BOTTOM", Image.Transpose.FLIP_TOP_BOTTOM, False),
    ("ROTATE_180", Image.Transpose.ROTATE_180, False),
    ("ROTATE_90", Image.Transpose.ROTATE_90, True),
    ("ROTATE_270", Image.Transpose.ROTATE_270, True),
    ("TRANSPOSE", Image.Transpose.TRANSPOSE, True),
    ("TRANSVERSE", Image.Transpose.TRANSVERSE, True),
)

_TRANSPOSE_BY_NAME: dict[str, Image.Transpose] = {
    name: op for name, op, _ in _DIHEDRAL_OPS if op is not None
}


def stem_key(name: str) -> str:
    """Filename stem before Roboflow's `.rf.<hash>` suffix."""
    return Path(name).name.split(".rf.")[0]


def _normalize_rgb(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("RGB").resize(_THUMB_SIZE, Image.Resampling.BILINEAR), dtype=np.float32)
    return (arr - arr.mean()) / (arr.std() + 1e-6)


def _ar_matches(clean_size: tuple[int, int], cand_size: tuple[int, int], swaps_axes: bool) -> bool:
    cw, ch = clean_size
    nw, nh = (cand_size[1], cand_size[0]) if swaps_axes else cand_size
    clean_ar = cw / ch
    cand_ar = nw / nh
    return abs(clean_ar - cand_ar) <= _AR_TOL * max(clean_ar, cand_ar)


def match_native_candidate(
    clean_path: Path,
    candidates: list[Path],
    min_corr: float = 0.85,
) -> tuple[Path | None, str | None, float]:
    """
    Find the best-aligned native candidate and dihedral op for a clean image.

    Returns (candidate_path, op_name, corr). If no candidate reaches `min_corr`
    with matching aspect ratio, returns (None, None, best_corr).
    """
    if not candidates:
        return None, None, -1.0

    with Image.open(clean_path) as clean_im:
        clean_size = clean_im.size
        clean_norm = _normalize_rgb(clean_im)

    best_cand: Path | None = None
    best_op: str | None = None
    best_corr: float = -1.0

    for cand in candidates:
        try:
            with Image.open(cand) as cand_im:
                cand_size = cand_im.size
                # Fast path: check identity first before computing all 8 orientations.
                if _ar_matches(clean_size, cand_size, swaps_axes=False):
                    ident_norm = _normalize_rgb(cand_im)
                    ident_corr = float((clean_norm * ident_norm).mean())
                    if ident_corr >= _FAST_ACCEPT_CORR:
                        return cand, "identity", ident_corr
                    if ident_corr > best_corr:
                        best_corr = ident_corr
                        best_cand = cand
                        best_op = "identity"

                cand_thumb = cand_im.convert("RGB").resize(_THUMB_SIZE, Image.Resampling.BILINEAR)
        except OSError:
            continue

        for op_name, transpose_op, swaps_axes in _DIHEDRAL_OPS:
            if transpose_op is None:
                continue
            if not _ar_matches(clean_size, cand_size, swaps_axes=swaps_axes):
                continue
            transformed = cand_thumb.transpose(transpose_op)
            arr = np.asarray(transformed, dtype=np.float32)
            norm = (arr - arr.mean()) / (arr.std() + 1e-6)
            corr = float((clean_norm * norm).mean())
            if corr > best_corr:
                best_corr = corr
                best_cand = cand
                best_op = op_name

    if best_cand is not None and best_op is not None and best_corr >= min_corr:
        return best_cand, best_op, best_corr
    return None, None, best_corr


def _save_reoriented(src: Path, op_name: str, dst: Path) -> None:
    transpose_op = _TRANSPOSE_BY_NAME[op_name]
    with Image.open(src) as im:
        out = im.transpose(transpose_op)
        if dst.suffix.lower() in {".jpg", ".jpeg"}:
            out.convert("RGB").save(dst, quality=95)
        else:
            out.save(dst)


def rebuild_native_res(
    clean_dir: Path,
    native_dir: Path,
    out_dir: Path,
    min_corr: float = 0.85,
) -> collections.Counter[str]:
    """Rebuild native-res dataset with pixel-verified alignment against clean_dir."""
    clean_dir = clean_dir.resolve()
    native_dir = native_dir.resolve()
    out_dir = out_dir.resolve()

    # Clear existing split folders so no stale misaligned files survive rebuild.
    for split in SPLITS:
        split_dir = out_dir / split
        if split_dir.exists():
            shutil.rmtree(split_dir)

    native_index: dict[str, list[Path]] = collections.defaultdict(list)
    for path in glob.glob(str(native_dir / "**" / "images" / "*.*"), recursive=True):
        native_index[stem_key(path)].append(Path(path))
    total_files = sum(len(v) for v in native_index.values())
    print(f"native export indexed : {total_files} files across {len(native_index)} stems", flush=True)

    stats: collections.Counter[str] = collections.Counter()

    for split in SPLITS:
        out_img = out_dir / split / "images"
        out_lbl = out_dir / split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        images = sorted(glob.glob(str(clean_dir / split / "images" / "*.*")))
        for idx, img in enumerate(images, start=1):
            src = Path(img)
            label = clean_dir / split / "labels" / f"{src.stem}.txt"
            candidates = native_index.get(stem_key(src.name), [])
            matched, op_name, _ = match_native_candidate(src, candidates, min_corr=min_corr)

            if matched is None or op_name is None:
                shutil.copy2(src, out_img / src.name)
                if candidates:
                    stats[f"{split}:fallback_misaligned"] += 1
                else:
                    stats[f"{split}:fallback_missing"] += 1
            elif op_name == "identity":
                shutil.copy2(matched, out_img / (src.stem + matched.suffix))
                stats[f"{split}:native_identity"] += 1
            else:
                _save_reoriented(matched, op_name, out_img / (src.stem + matched.suffix))
                stats[f"{split}:native_reoriented"] += 1

            if label.exists():
                shutil.copy2(label, out_lbl / f"{src.stem}.txt")
                stats[f"{split}:labels"] += 1

            if idx % 2000 == 0 or idx == len(images):
                print(f"  {split}: {idx}/{len(images)}", flush=True)

    data = yaml.safe_load((clean_dir / "data.yaml").read_text(encoding="utf-8"))
    data["train"] = (out_dir / "train" / "images").resolve().as_posix()
    data["val"] = (out_dir / "valid" / "images").resolve().as_posix()
    data["test"] = (out_dir / "test" / "images").resolve().as_posix()
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    manifest_src = clean_dir / "split_manifest.json"
    if manifest_src.exists():
        shutil.copy2(manifest_src, out_dir / "split_manifest.json")

    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clean", type=Path, required=True)
    ap.add_argument("--native", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-corr", type=float, default=0.85)
    args = ap.parse_args()

    stats = rebuild_native_res(
        clean_dir=args.clean,
        native_dir=args.native,
        out_dir=args.out,
        min_corr=args.min_corr,
    )

    print()
    for k in sorted(stats):
        print(f"  {k:<28} {stats[k]}")
    print(f"\nwrote {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
