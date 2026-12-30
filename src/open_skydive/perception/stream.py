"""Layer 1: Continuous >=15 FPS Local Perception Stream and SharedState."""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from open_skydive.config import PerceptionConfig
from open_skydive.models import FrameRecord, OCRSpan, ScreenDelta, UIControl
from open_skydive.perception.adapter import build_keyframe_strip
from open_skydive.perception.capture import ScreenCapturer, create_capturer
from open_skydive.perception.diff import compute_frame_diff
from open_skydive.perception.ocr import LocalOCR, create_ocr_engine
from open_skydive.perception.uia import UIAExtractor, create_uia_extractor


def _get_cursor_xy() -> tuple[int, int]:
    try:
        import ctypes

        class _POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        pt = _POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
    except Exception:
        pass
    try:
        import pyautogui

        pos = pyautogui.position()
        return (int(pos.x), int(pos.y))
    except Exception:
        return (0, 0)


class SharedState:
    """Thread-safe in-memory state shared across all 4 layers."""

    def __init__(self, ring_buffer_size: int = 30) -> None:
        self._lock = threading.RLock()
        self._frames: deque[FrameRecord] = deque(maxlen=ring_buffer_size)
        self._keyframes: deque[FrameRecord] = deque(maxlen=8)
        self._latest_delta: ScreenDelta | None = None
        self._delta_event = threading.Event()
        self._version = 0

    def push_frame(self, record: FrameRecord, is_keyframe: bool) -> None:
        with self._lock:
            self._frames.append(record)
            if is_keyframe:
                self._keyframes.append(record)

    def update_delta(self, delta: ScreenDelta) -> None:
        with self._lock:
            self._latest_delta = delta
            self._version += 1
            self._delta_event.set()

    @property
    def latest_delta(self) -> ScreenDelta | None:
        with self._lock:
            return self._latest_delta

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def recent_keyframes(self, count: int = 4) -> list[FrameRecord]:
        with self._lock:
            if self._keyframes:
                return list(self._keyframes)[-count:]
            return list(self._frames)[-count:]

    def wait_for_update(self, last_version: int, timeout: float = 0.25) -> ScreenDelta | None:
        if self.version > last_version:
            return self.latest_delta
        self._delta_event.wait(timeout=timeout)
        self._delta_event.clear()
        if self.version > last_version:
            return self.latest_delta
        return None


class PerceptionStream:
    """Continuous >=15-30 FPS local perception loop.

    Design principle:
    - The capture + numpy diff loop NEVER blocks on UIA or OCR.
    - UIA and dirty-rect OCR run asynchronously in a background enrichment thread so
      the capture stream reliably sustains >= 15-30 FPS even on heavy screens.
    """

    def __init__(
        self,
        config: PerceptionConfig,
        capturer: ScreenCapturer | None = None,
        uia: UIAExtractor | None = None,
        ocr: LocalOCR | None = None,
    ) -> None:
        self.config = config
        self.state = SharedState(ring_buffer_size=config.ring_buffer_size)
        self._capturer = capturer
        self._uia = uia
        self._ocr = ocr

        self._stop = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._enrich_thread: threading.Thread | None = None

        self._enrich_lock = threading.Lock()
        self._pending_rgb: np.ndarray | None = None
        self._pending_dirty = []
        self._cached_window: str = ""
        self._cached_controls: list[UIControl] = []
        self._cached_ocr: list[OCRSpan] = []

        self.backend_name: str = "uninitialized"
        self.ocr_backend_name: str = "uninitialized"

    def start(self) -> None:
        if self._capturer is None:
            self._capturer = create_capturer(
                monitor_index=self.config.monitor_index,
                prefer_dxcam=self.config.prefer_dxcam,
            )
        if self._uia is None:
            self._uia = create_uia_extractor(enabled=self.config.enable_uia)
        if self._ocr is None:
            self._ocr = create_ocr_engine(enabled=self.config.enable_ocr)

        self.backend_name = getattr(self._capturer, "backend_name", "custom")
        self.ocr_backend_name = getattr(self._ocr, "backend_name", "custom")

        self._stop.clear()
        self._capture_thread = threading.Thread(
            target=self._capture_loop, name="skydive-capture", daemon=True
        )
        self._enrich_thread = threading.Thread(
            target=self._enrich_loop, name="skydive-enrich", daemon=True
        )
        self._capture_thread.start()
        self._enrich_thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=2.0)
        if self._enrich_thread is not None:
            self._enrich_thread.join(timeout=2.0)
        if self._capturer is not None:
            self._capturer.close()

    def export_keyframe_strip(self, filename: str = "keyframe_strip.jpg") -> str | None:
        frames = self.state.recent_keyframes(self.config.keyframe_strip_count)
        path = build_keyframe_strip(
            frames=frames,
            output_path=self.config.artifact_dir / filename,
            tile_width=self.config.keyframe_tile_width,
            max_tiles=self.config.keyframe_strip_count,
        )
        return str(path) if path is not None else None

    def _capture_loop(self) -> None:
        assert self._capturer is not None
        frame_period = 1.0 / max(1.0, self.config.target_fps)
        prev_rgb: np.ndarray | None = None
        seq = 0
        fps_window: deque[float] = deque(maxlen=30)

        while not self._stop.is_set():
            t0 = time.perf_counter()
            rgb = self._capturer.grab()
            if rgb is None:
                time.sleep(0.005)
                continue

            seq += 1
            now = time.time()
            change_ratio, dirty_rects = compute_frame_diff(
                prev_rgb=prev_rgb,
                curr_rgb=rgb,
                downscale_width=self.config.diff_downscale_width,
                pixel_threshold=self.config.diff_pixel_threshold,
            )
            prev_rgb = rgb
            is_keyframe = seq == 1 or change_ratio >= self.config.min_change_ratio

            record = FrameRecord(
                seq=seq,
                timestamp=now,
                image_rgb=rgb,
                change_ratio=change_ratio,
                dirty_rects=dirty_rects,
            )
            self.state.push_frame(record, is_keyframe=is_keyframe)

            if is_keyframe:
                with self._enrich_lock:
                    self._pending_rgb = rgb
                    self._pending_dirty = dirty_rects

            capture_ms = (time.perf_counter() - t0) * 1000.0
            fps_window.append(now)
            if len(fps_window) >= 2:
                span = max(1e-6, fps_window[-1] - fps_window[0])
                fps = (len(fps_window) - 1) / span
            else:
                fps = self.config.target_fps

            with self._enrich_lock:
                win_title = self._cached_window
                controls = list(self._cached_controls)
                ocr_spans = list(self._cached_ocr)

            h, w = rgb.shape[:2]
            delta = ScreenDelta(
                seq=seq,
                timestamp=now,
                fps=fps,
                capture_ms=capture_ms,
                screen_width=w,
                screen_height=h,
                change_ratio=change_ratio,
                dirty_rects=dirty_rects,
                active_window=win_title,
                cursor_xy=_get_cursor_xy(),
                controls=controls,
                ocr_spans=ocr_spans,
            )
            self.state.update_delta(delta)

            elapsed = time.perf_counter() - t0
            sleep_for = frame_period - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

    def _enrich_loop(self) -> None:
        assert self._uia is not None
        assert self._ocr is not None
        last_uia = 0.0
        last_ocr = 0.0

        while not self._stop.is_set():
            now = time.perf_counter()
            did_work = False

            if self.config.enable_uia and (now - last_uia) >= self.config.uia_interval_sec:
                title, controls = self._uia.snapshot()
                with self._enrich_lock:
                    self._cached_window = title
                    self._cached_controls = controls
                last_uia = time.perf_counter()
                did_work = True

            if self.config.enable_ocr and (now - last_ocr) >= self.config.ocr_interval_sec:
                with self._enrich_lock:
                    rgb = self._pending_rgb
                    dirty = list(self._pending_dirty)
                    self._pending_rgb = None
                    self._pending_dirty = []
                if rgb is not None:
                    spans = self._ocr.extract(rgb, regions=dirty or None)
                    with self._enrich_lock:
                        self._cached_ocr = spans
                    last_ocr = time.perf_counter()
                    did_work = True

            if not did_work:
                time.sleep(0.02)
