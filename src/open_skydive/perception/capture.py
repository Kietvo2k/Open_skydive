"""High-speed screen capture (>= 15-60 FPS) with dxcam (DXGI) and mss fallback."""

from __future__ import annotations

import time
from typing import Protocol

import numpy as np


class ScreenCapturer(Protocol):
    """Protocol for pluggable screen capture backends."""

    backend_name: str

    def grab(self) -> np.ndarray | None: ...
    def close(self) -> None: ...


class MssCapturer:
    """Cross-platform fast screen capture using mss (typically 25-60 FPS on Windows)."""

    backend_name = "mss"

    def __init__(self, monitor_index: int = 1) -> None:
        import mss

        self._sct = mss.mss()
        monitors = self._sct.monitors
        idx = monitor_index if 0 <= monitor_index < len(monitors) else 1
        self._monitor = monitors[idx]

    def grab(self) -> np.ndarray | None:
        raw = self._sct.grab(self._monitor)
        # mss returns BGRA; convert to RGB view without extra PIL copies
        arr = np.asarray(raw, dtype=np.uint8)
        return arr[:, :, 2::-1].copy()

    def close(self) -> None:
        self._sct.close()


class DxcamCapturer:
    """Windows DXGI Desktop Duplication capturer (60+ FPS, ultra-low CPU)."""

    backend_name = "dxcam"

    def __init__(self, monitor_index: int = 0) -> None:
        import dxcam

        # dxcam output_idx is 0-based while mss monitor 1 is primary
        output_idx = max(0, monitor_index - 1) if monitor_index > 0 else 0
        self._camera = dxcam.create(output_idx=output_idx, output_color="RGB")
        self._last_frame: np.ndarray | None = None

    def grab(self) -> np.ndarray | None:
        frame = self._camera.grab()
        if frame is not None:
            self._last_frame = frame
            return frame
        # DXGI returns None when the desktop has not redrawn; reuse last frame
        return self._last_frame

    def close(self) -> None:
        if hasattr(self._camera, "release"):
            self._camera.release()


def create_capturer(monitor_index: int = 1, prefer_dxcam: bool = True) -> ScreenCapturer:
    """Create the fastest available capturer with graceful fallback."""
    if prefer_dxcam:
        try:
            cap = DxcamCapturer(monitor_index=monitor_index)
            # Verify DXGI can acquire a frame
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 0.25:
                if cap.grab() is not None:
                    return cap
                time.sleep(0.01)
            cap.close()
        except Exception:
            pass
    return MssCapturer(monitor_index=monitor_index)
