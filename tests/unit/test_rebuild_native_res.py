"""
tests/unit/test_rebuild_native_res.py
--------------------------------------
Unit tests for scripts/rebuild_native_res.py alignment verification.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from rebuild_native_res import match_native_candidate, rebuild_native_res


def _make_asymmetric_image(size: tuple[int, int] = (96, 64)) -> Image.Image:
    """Create an asymmetric RGB pattern so every dihedral orientation is unique."""
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            arr[y, x, 0] = int(255 * x / w)
            arr[y, x, 1] = int(255 * y / h)
            arr[y, x, 2] = 220 if (x < w // 3 and y < h // 4) else 30
    return Image.fromarray(arr, mode="RGB")


def _corr(a: Image.Image, b: Image.Image) -> float:
    x = np.asarray(a.convert("RGB").resize((64, 64)), dtype=np.float32)
    y = np.asarray(b.convert("RGB").resize((64, 64)), dtype=np.float32)
    x0 = (x - x.mean()) / (x.std() + 1e-6)
    y0 = (y - y.mean()) / (y.std() + 1e-6)
    return float((x0 * y0).mean())


class TestMatchNativeCandidate:

    def test_exact_match_returns_identity(self, tmp_path: Path) -> None:
        base = _make_asymmetric_image((96, 64))
        clean_path = tmp_path / "clean.png"
        native_path = tmp_path / "native.png"
        base.resize((48, 32), Image.Resampling.BILINEAR).save(clean_path)
        base.save(native_path)

        matched, op, corr = match_native_candidate(clean_path, [native_path])
        assert matched == native_path
        assert op == "identity"
        assert corr >= 0.99

    def test_flipped_candidate_detected_and_reoriented(self, tmp_path: Path) -> None:
        clean_dir = tmp_path / "clean"
        native_dir = tmp_path / "native"
        out_dir = tmp_path / "out"
        for split in ("train", "valid", "test"):
            (clean_dir / split / "images").mkdir(parents=True)
            (clean_dir / split / "labels").mkdir(parents=True)
        (native_dir / "train" / "images").mkdir(parents=True)

        base = _make_asymmetric_image((96, 64))
        clean_img = base.resize((48, 32), Image.Resampling.BILINEAR)
        flipped_native = base.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        clean_path = clean_dir / "train" / "images" / "sample_jpg.rf.aaa.png"
        native_path = native_dir / "train" / "images" / "sample_jpg.rf.bbb.png"
        clean_img.save(clean_path)
        flipped_native.save(native_path)
        (clean_dir / "train" / "labels" / "sample_jpg.rf.aaa.txt").write_text("0 0.2 0.2 0.1 0.1\n", encoding="utf-8")
        (clean_dir / "data.yaml").write_text("nc: 1\nnames: [bacteria]\n", encoding="utf-8")

        matched, op, corr = match_native_candidate(clean_path, [native_path])
        assert matched == native_path
        assert op == "FLIP_LEFT_RIGHT"
        assert corr >= 0.99

        stats = rebuild_native_res(clean_dir, native_dir, out_dir)
        assert stats["train:native_reoriented"] == 1

        rebuilt_path = out_dir / "train" / "images" / "sample_jpg.rf.aaa.png"
        with Image.open(rebuilt_path) as rebuilt_im:
            assert rebuilt_im.size == (96, 64)
            assert _corr(clean_img, rebuilt_im) >= 0.99

    def test_unrelated_candidate_falls_back_to_clean(self, tmp_path: Path) -> None:
        clean_dir = tmp_path / "clean"
        native_dir = tmp_path / "native"
        out_dir = tmp_path / "out"
        for split in ("train", "valid", "test"):
            (clean_dir / split / "images").mkdir(parents=True)
            (clean_dir / split / "labels").mkdir(parents=True)
        (native_dir / "train" / "images").mkdir(parents=True)

        base = _make_asymmetric_image((96, 64))
        # Different image (cropped quadrant + inverted colors).
        unrelated = Image.fromarray(255 - np.asarray(base.crop((0, 0, 48, 32))))

        clean_path = clean_dir / "train" / "images" / "sample_jpg.rf.aaa.png"
        native_path = native_dir / "train" / "images" / "sample_jpg.rf.bbb.png"
        base.resize((48, 32), Image.Resampling.BILINEAR).save(clean_path)
        unrelated.save(native_path)
        (clean_dir / "data.yaml").write_text("nc: 1\nnames: [bacteria]\n", encoding="utf-8")

        matched, op, corr = match_native_candidate(clean_path, [native_path])
        assert matched is None
        assert op is None
        assert corr < 0.85

        stats = rebuild_native_res(clean_dir, native_dir, out_dir)
        assert stats["train:fallback_misaligned"] == 1
        rebuilt_path = out_dir / "train" / "images" / "sample_jpg.rf.aaa.png"
        with Image.open(rebuilt_path) as rebuilt_im:
            assert rebuilt_im.size == (48, 32)
