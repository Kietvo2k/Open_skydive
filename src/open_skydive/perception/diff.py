"""Fast vectorized frame differencing and dirty-rect extraction."""

from __future__ import annotations

import numpy as np

from open_skydive.models import BBox


def _to_small_luma(rgb: np.ndarray, target_width: int) -> tuple[np.ndarray, float, float]:
    """Downscale RGB frame by integer stride to a compact grayscale grid."""
    h, w = rgb.shape[:2]
    step = max(1, w // target_width)
    small = rgb[::step, ::step]
    # Fast integer luma approximation: (77*R + 150*G + 29*B) >> 8
    luma = (
        (
            small[:, :, 0].astype(np.uint16) * 77
            + small[:, :, 1].astype(np.uint16) * 150
            + small[:, :, 2].astype(np.uint16) * 29
        )
        >> 8
    ).astype(np.uint8)
    scale_x = w / luma.shape[1]
    scale_y = h / luma.shape[0]
    return luma, scale_x, scale_y


def compute_frame_diff(
    prev_rgb: np.ndarray | None,
    curr_rgb: np.ndarray,
    downscale_width: int = 320,
    pixel_threshold: int = 18,
    grid_cols: int = 8,
    grid_rows: int = 6,
) -> tuple[float, list[BBox]]:
    """Return (change_ratio, dirty_rects) in < 3 ms using numpy."""
    h, w = curr_rgb.shape[:2]
    if prev_rgb is None or prev_rgb.shape != curr_rgb.shape:
        return 1.0, [BBox(x=0, y=0, w=w, h=h)]

    luma_prev, _, _ = _to_small_luma(prev_rgb, downscale_width)
    luma_curr, scale_x, scale_y = _to_small_luma(curr_rgb, downscale_width)

    diff = np.abs(luma_curr.astype(np.int16) - luma_prev.astype(np.int16))
    changed = diff > pixel_threshold
    change_ratio = float(changed.mean())
    if change_ratio == 0.0:
        return 0.0, []

    sh, sw = changed.shape
    cell_h = max(1, sh // grid_rows)
    cell_w = max(1, sw // grid_cols)
    dirty_rects: list[BBox] = []

    for r in range(grid_rows):
        y0 = r * cell_h
        y1 = sh if r == grid_rows - 1 else (r + 1) * cell_h
        for c in range(grid_cols):
            x0 = c * cell_w
            x1 = sw if c == grid_cols - 1 else (c + 1) * cell_w
            cell = changed[y0:y1, x0:x1]
            if cell.size > 0 and float(cell.mean()) > 0.01:
                bx = int(x0 * scale_x)
                by = int(y0 * scale_y)
                bw = min(w - bx, max(1, int((x1 - x0) * scale_x)))
                bh = min(h - by, max(1, int((y1 - y0) * scale_y)))
                dirty_rects.append(BBox(x=bx, y=by, w=bw, h=bh))

    return change_ratio, _merge_adjacent_rects(dirty_rects)


def _merge_adjacent_rects(rects: list[BBox], max_rects: int = 4) -> list[BBox]:
    """Merge dirty rects into a small bounded set of bounding boxes for OCR."""
    if len(rects) <= max_rects:
        return rects
    # Merge into one union box if too fragmented to avoid redundant OCR passes
    min_x = min(r.x for r in rects)
    min_y = min(r.y for r in rects)
    max_x = max(r.x + r.w for r in rects)
    max_y = max(r.y + r.h for r in rects)
    return [BBox(x=min_x, y=min_y, w=max_x - min_x, h=max_y - min_y)]
