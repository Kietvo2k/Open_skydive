"""Pluggable local OCR running only on dirty screen regions."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from open_skydive.models import BBox, OCRSpan


class LocalOCR(Protocol):
    """Protocol for local OCR engines."""

    backend_name: str

    def extract(self, rgb: np.ndarray, regions: list[BBox] | None = None) -> list[OCRSpan]: ...


class NullOCR:
    """No-op fallback when OCR is disabled or missing."""

    backend_name = "none"

    def extract(self, rgb: np.ndarray, regions: list[BBox] | None = None) -> list[OCRSpan]:
        return []


class RapidOCREngine:
    """Fast local OCR powered by rapidocr-onnxruntime."""

    backend_name = "rapidocr-onnxruntime"

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self._engine = RapidOCR()

    def extract(self, rgb: np.ndarray, regions: list[BBox] | None = None) -> list[OCRSpan]:
        h, w = rgb.shape[:2]
        rois = regions if regions else [BBox(x=0, y=0, w=w, h=h)]
        spans: list[OCRSpan] = []

        for roi in rois:
            x0 = max(0, min(w - 1, roi.x))
            y0 = max(0, min(h - 1, roi.y))
            x1 = max(x0 + 1, min(w, roi.x + roi.w))
            y1 = max(y0 + 1, min(h, roi.y + roi.h))
            crop = rgb[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            result, _ = self._engine(crop)
            if not result:
                continue
            for item in result:
                pts, text, score = item[0], str(item[1]).strip(), float(item[2])
                if not text:
                    continue
                xs = [int(p[0]) for p in pts]
                ys = [int(p[1]) for p in pts]
                bx = x0 + min(xs)
                by = y0 + min(ys)
                bw = max(1, max(xs) - min(xs))
                bh = max(1, max(ys) - min(ys))
                spans.append(
                    OCRSpan(
                        text=text,
                        bbox=BBox(x=bx, y=by, w=bw, h=bh),
                        confidence=score,
                    )
                )
        return spans


def create_ocr_engine(enabled: bool = True) -> LocalOCR:
    """Create RapidOCR engine if installed, else return NullOCR."""
    if not enabled:
        return NullOCR()
    try:
        return RapidOCREngine()
    except Exception:
        return NullOCR()
