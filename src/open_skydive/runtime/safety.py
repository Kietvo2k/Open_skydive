"""Human-override monitor (mouse movement / Esc kill-switch) and action approval gate."""

from __future__ import annotations

import math
import threading
import time
from typing import Callable

from open_skydive.config import SafetyConfig
from open_skydive.models import ActionSpec, ActionType, RiskLevel


class ApprovalGate:
    """Classifies OS actions by risk and enforces human confirmation on risky steps."""

    _RISKY_KEYWORDS = (
        "rm -rf",
        "del /f",
        "format ",
        "shutdown",
        "remove-item",
        "drop table",
        "transfer",
        "pay now",
        "checkout",
    )

    def __init__(
        self,
        config: SafetyConfig,
        confirm_callback: Callable[[ActionSpec], bool] | None = None,
    ) -> None:
        self.config = config
        self._confirm_callback = confirm_callback
        self._blocked_hotkeys = {k.lower().strip() for k in config.blocked_hotkeys}

    def classify(self, action: ActionSpec) -> RiskLevel:
        if action.risk == RiskLevel.BLOCKED:
            return RiskLevel.BLOCKED

        if action.action == ActionType.HOTKEY and action.keys:
            combo = "+".join(k.lower().strip() for k in action.keys)
            if combo in self._blocked_hotkeys:
                return RiskLevel.BLOCKED

        if action.action == ActionType.TYPE_TEXT and action.text:
            low = action.text.lower()
            if any(kw in low for kw in self._RISKY_KEYWORDS):
                return RiskLevel.CONFIRM

        return action.risk

    def check(self, action: ActionSpec) -> tuple[bool, RiskLevel, str]:
        risk = self.classify(action)
        if risk == RiskLevel.BLOCKED:
            return False, risk, f"Blocked by safety policy: {action.action.value}"
        if risk == RiskLevel.CONFIRM and self.config.require_approval_for_risky:
            if self._confirm_callback is None:
                return False, risk, "Requires explicit user confirmation (no approval callback set)"
            approved = bool(self._confirm_callback(action))
            if not approved:
                return False, risk, "User declined confirmation"
        return True, risk, "approved"


class HumanOverrideMonitor:
    """Detects human mouse movement or Esc kill-switch and aborts agent execution immediately."""

    def __init__(self, config: SafetyConfig) -> None:
        self.config = config
        self._aborted = threading.Event()
        self._abort_reason = ""
        self._lock = threading.Lock()
        self._expected_mouse_until = 0.0
        self._last_xy: tuple[int, int] | None = None
        self._mouse_listener = None
        self._key_listener = None

    @property
    def is_aborted(self) -> bool:
        return self._aborted.is_set()

    @property
    def abort_reason(self) -> str:
        with self._lock:
            return self._abort_reason

    def trigger_abort(self, reason: str) -> None:
        with self._lock:
            self._abort_reason = reason
        self._aborted.set()

    def reset(self) -> None:
        with self._lock:
            self._abort_reason = ""
            self._last_xy = None
        self._aborted.clear()

    def mark_agent_mouse_motion(self, duration_sec: float = 0.25) -> None:
        """Suppress false-positive override while the executor intentionally moves the cursor."""
        with self._lock:
            self._expected_mouse_until = time.perf_counter() + duration_sec

    def start(self) -> None:
        if not self.config.enable_human_override:
            return
        try:
            from pynput import keyboard, mouse

            def on_move(x: int, y: int) -> None:
                now = time.perf_counter()
                with self._lock:
                    if now <= self._expected_mouse_until:
                        self._last_xy = (x, y)
                        return
                    if self._last_xy is None:
                        self._last_xy = (x, y)
                        return
                    dist = math.hypot(x - self._last_xy[0], y - self._last_xy[1])
                    self._last_xy = (x, y)
                if dist >= self.config.human_mouse_move_threshold_px:
                    self.trigger_abort(f"Human mouse override ({dist:.0f}px)")

            def on_press(key: object) -> None:
                name = getattr(key, "name", str(key)).lower()
                if name == self.config.kill_switch_key.lower():
                    self.trigger_abort(f"Kill-switch key pressed ({name})")

            self._mouse_listener = mouse.Listener(on_move=on_move)
            self._key_listener = keyboard.Listener(on_press=on_press)
            self._mouse_listener.daemon = True
            self._key_listener.daemon = True
            self._mouse_listener.start()
            self._key_listener.start()
        except Exception:
            # Headless or restricted environment: monitor stays usable via manual trigger_abort()
            pass

    def stop(self) -> None:
        for listener in (self._mouse_listener, self._key_listener):
            if listener is not None:
                try:
                    listener.stop()
                except Exception:
                    pass
        self._mouse_listener = None
        self._key_listener = None
