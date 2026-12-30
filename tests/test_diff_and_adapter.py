"""Tests for Layer 1 frame diffing and Model-Agnostic Keyframe Strip adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from open_skydive.models import FrameRecord
from open_skydive.perception.adapter import build_keyframe_strip
from open_skydive.perception.diff import compute_frame_diff


def test_frame_diff_identical_returns_zero():
    frame = np.full((360, 640, 3), 100, dtype=np.uint8)
    ratio, rects = compute_frame_diff(frame, frame.copy())
    assert ratio == 0.0
    assert rects == []


def test_frame_diff_localized_change_produces_dirty_rect():
    prev = np.zeros((360, 640, 3), dtype=np.uint8)
    curr = prev.copy()
    curr[20:100, 40:160, :] = 220

    ratio, rects = compute_frame_diff(prev, curr)
    assert 0.01 < ratio < 0.25
    assert len(rects) >= 1
    assert any(r.x <= 60 and r.y <= 40 for r in rects)


def test_keyframe_strip_stitches_four_tiles(tmp_path: Path):
    frames = [
        FrameRecord(
            seq=i + 1,
            timestamp=1000.0 + i * 0.2,
            image_rgb=np.full((180, 320, 3), 40 * (i + 1), dtype=np.uint8),
            change_ratio=0.1 * (i + 1),
        )
        for i in range(4)
    ]
    out = build_keyframe_strip(frames, tmp_path / "strip.jpg", tile_width=320, max_tiles=4)
    assert out is not None and out.exists()
    with Image.open(out) as img:
        assert img.size == (640, 360)
