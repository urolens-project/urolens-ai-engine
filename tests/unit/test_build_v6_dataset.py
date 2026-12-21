"""
tests/unit/test_build_v6_dataset.py
-----------------------------------
Unit tests for scripts/build_v6_hires_dataset.py.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import pytest
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from build_v6_hires_dataset import (
    OPENURINE_TO_UROLENS,
    UROLENS_CLASSES,
    build_v6_dataset,
    remap_openurine_label,
)


def _make_image_bytes(color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestRemapOpenUrineLabel:

    def test_maps_all_target_classes(self) -> None:
        lines = [f"{src} 0.5 0.5 0.1 0.1" for src in sorted(OPENURINE_TO_UROLENS)]
        remapped, counts = remap_openurine_label("\n".join(lines))
        assert len(remapped) == len(OPENURINE_TO_UROLENS)
        assert set(counts.keys()) == set(range(len(UROLENS_CLASSES)))
        assert sum(counts.values()) == len(OPENURINE_TO_UROLENS)

    def test_drops_unmapped_classes(self) -> None:
        raw = "\n".join(
            [
                "1 0.5 0.5 0.1 0.1",   # Amorphous -> dropped
                "2 0.4 0.4 0.2 0.2",   # Artifact -> dropped
                "3 0.2 0.3 0.05 0.05", # Bacteria -> 0
                "36 0.6 0.6 0.1 0.1",  # WBC Clump -> dropped
            ]
        )
        remapped, counts = remap_openurine_label(raw)
        assert remapped == ["0 0.2 0.3 0.05 0.05"]
        assert dict(counts) == {0: 1}

    def test_empty_when_only_dropped_classes(self) -> None:
        remapped, counts = remap_openurine_label("1 0.5 0.5 0.1 0.1\n27 0.2 0.2 0.1 0.1\n")
        assert remapped == []
        assert not counts

    def test_rejects_non_five_column_line(self) -> None:
        with pytest.raises(ValueError, match="5-column YOLO box"):
            remap_openurine_label("3 0.1 0.2 0.3 0.4 0.5 0.6")


class TestBuildV6Dataset:

    def test_end_to_end_splits_dedups_and_writes_portable_yaml(self, tmp_path: Path) -> None:
        hires = tmp_path / "hires"
        for split in ("train", "valid", "test"):
            (hires / split / "images").mkdir(parents=True)
            (hires / split / "labels").mkdir(parents=True)

        # Synthetic hires dataset: 1 image per split; test image reused as duplicate in OpenUrine.
        train_img = _make_image_bytes((10, 20, 30))
        valid_img = _make_image_bytes((40, 50, 60))
        test_img = _make_image_bytes((70, 80, 90))
        (hires / "train" / "images" / "t1.png").write_bytes(train_img)
        (hires / "train" / "labels" / "t1.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        (hires / "valid" / "images" / "v1.png").write_bytes(valid_img)
        (hires / "valid" / "labels" / "v1.txt").write_text("3 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        (hires / "test" / "images" / "s1.png").write_bytes(test_img)
        (hires / "test" / "labels" / "s1.txt").write_text("2 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        (hires / "split_manifest.json").write_text(json.dumps({"source_images": 10}), encoding="utf-8")

        # Synthetic OpenUrine zip: 5 valid unique, 1 duplicate of test, 1 dropped-only.
        ou_zip = tmp_path / "OpenUrine.zip"
        with zipfile.ZipFile(ou_zip, "w") as zf:
            for i in range(5):
                # Distinct gradient patterns avoid identical flat-image dHash (0).
                img = Image.new("RGB", (32, 32), (0, 0, 0))
                for x in range(32):
                    for y in range(32):
                        v = (x * (i + 1) + y * (i + 3)) % 256
                        img.putpixel((x, y), (v, (v + i * 40) % 256, (255 - v)))
                buf = io.BytesIO()
                img.save(buf, format="JPEG")
                ext = ".JPG" if i == 0 else ".jpg"
                zf.writestr(f"OpenUrine/Data/ou_{i}{ext}", buf.getvalue())
                zf.writestr(
                    f"OpenUrine/Data/ou_{i}.txt",
                    "3 0.5 0.5 0.1 0.1\n25 0.2 0.2 0.1 0.1\n",
                )
            # Duplicate of test_img (exact bytes + identical dHash).
            zf.writestr("OpenUrine/Data/dup_test.png", test_img)
            zf.writestr("OpenUrine/Data/dup_test.txt", "3 0.5 0.5 0.1 0.1\n")
            # Only dropped class (Artifact=2).
            zf.writestr("OpenUrine/Data/only_artifact.png", _make_image_bytes((1, 2, 3)))
            zf.writestr("OpenUrine/Data/only_artifact.txt", "2 0.5 0.5 0.1 0.1\n")

        # Synthetic negatives folder.
        neg_dir = tmp_path / "negatives"
        neg_dir.mkdir()
        for i in range(3):
            (neg_dir / f"coco_{i}.png").write_bytes(_make_image_bytes((i * 50, 10, 20)))

        dst = tmp_path / "out_v6"
        zip_out = tmp_path / "out_v6.zip"
        manifest = build_v6_dataset(
            hires_dir=hires,
            openurine_zip=ou_zip,
            negatives_dir=neg_dir,
            dst_dir=dst,
            openurine_holdout=0.2,
            neg_count=2,
            seed=0,
            zip_out=zip_out,
        )

        # OpenUrine counts: 5 unique kept -> 1 openurine_test, 4 train; 1 dup skipped, 1 empty skipped.
        assert manifest["openurine_skipped_dup"] == 1
        assert manifest["openurine_skipped_empty"] == 1
        assert manifest["openurine_test"] == 1
        assert manifest["openurine_train"] == 4
        assert manifest["negatives_count"] == 2
        assert manifest["train_total"] == 1 + 4 + 2

        # Bacteria boxes jumped from 1 -> 5 (1 hires + 4 OpenUrine train).
        assert manifest["train_boxes_before_openurine"]["bacteria"] == 1
        assert manifest["train_boxes_after_openurine"]["bacteria"] == 5
        assert manifest["openurine_test_boxes"]["bacteria"] == 1

        # valid / test untouched.
        assert [p.name for p in (dst / "valid" / "images").iterdir()] == ["v1.png"]
        assert [p.name for p in (dst / "test" / "images").iterdir()] == ["s1.png"]

        # Negatives have empty label files with matching `neg_` prefix.
        neg_imgs = sorted(p for p in (dst / "train" / "images").iterdir() if p.name.startswith("neg_"))
        assert len(neg_imgs) == 2
        for neg_img in neg_imgs:
            assert (dst / "train" / "labels" / f"{neg_img.stem}.txt").read_text(encoding="utf-8") == ""

        # Portable relative YAML paths.
        data_cfg = yaml.safe_load((dst / "data.yaml").read_text(encoding="utf-8"))
        so4_cfg = yaml.safe_load((dst / "openurine_so4.yaml").read_text(encoding="utf-8"))
        assert data_cfg["path"] == "."
        assert data_cfg["test"] == "test/images"
        assert so4_cfg["path"] == "."
        assert so4_cfg["test"] == "openurine_test/images"
        assert data_cfg["names"] == list(UROLENS_CLASSES)

        # Output zip created and contains data.yaml.
        assert zip_out.exists()
        with zipfile.ZipFile(zip_out, "r") as zf:
            assert "data.yaml" in zf.namelist()
            assert "openurine_so4.yaml" in zf.namelist()
