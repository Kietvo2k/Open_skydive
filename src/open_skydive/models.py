"""Core data models shared across all 4 layers."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    SAFE = "safe"
    CONFIRM = "confirm"
    BLOCKED = "blocked"


class ActionType(str, Enum):
    NOOP = "noop"
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    MOVE = "move"
    TYPE_TEXT = "type_text"
    HOTKEY = "hotkey"
    SCROLL = "scroll"
    WAIT = "wait"


class BBox(BaseModel):
    """Axis-aligned screen rectangle in physical pixels."""

    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)


class UIControl(BaseModel):
    """Lightweight UI Automation control descriptor."""

    id: int
    name: str
    control_type: str
    bbox: BBox
    enabled: bool = True


class OCRSpan(BaseModel):
    """Text box extracted by local OCR."""

    text: str
    bbox: BBox
    confidence: float = 1.0


class ScreenDelta(BaseModel):
    """Compact, model-agnostic state snapshot emitted by Layer 1."""

    seq: int
    timestamp: float = Field(default_factory=time.time)
    fps: float = 0.0
    capture_ms: float = 0.0
    screen_width: int = 0
    screen_height: int = 0
    change_ratio: float = 0.0
    dirty_rects: list[BBox] = Field(default_factory=list)
    active_window: str = ""
    cursor_xy: tuple[int, int] = (0, 0)
    controls: list[UIControl] = Field(default_factory=list)
    ocr_spans: list[OCRSpan] = Field(default_factory=list)
    keyframe_strip_path: str | None = None

    def to_compact_prompt_dict(self, max_controls: int = 35, max_ocr: int = 40) -> dict[str, Any]:
        """Compact JSON representation minimizing cloud token usage."""
        return {
            "seq": self.seq,
            "fps": round(self.fps, 1),
            "screen": [self.screen_width, self.screen_height],
            "change_ratio": round(self.change_ratio, 4),
            "active_window": self.active_window,
            "cursor": list(self.cursor_xy),
            "controls": [
                {
                    "id": c.id,
                    "type": c.control_type,
                    "name": c.name[:60],
                    "xy": list(c.bbox.center),
                }
                for c in self.controls[:max_controls]
            ],
            "ocr": [
                {
                    "t": o.text[:80],
                    "xy": list(o.bbox.center),
                }
                for o in self.ocr_spans[:max_ocr]
            ],
            "keyframe_strip": self.keyframe_strip_path,
        }


class ActionSpec(BaseModel):
    """Typed OS input action."""

    action: ActionType = ActionType.NOOP
    x: int | None = None
    y: int | None = None
    target_control_id: int | None = None
    text: str | None = None
    keys: list[str] = Field(default_factory=list)
    scroll_dy: int = 0
    wait_ms: int = 0
    reason: str = ""
    risk: RiskLevel = RiskLevel.SAFE


class ReflexRule(BaseModel):
    """Local micro-policy executed by Layer 2 at >=15 FPS without cloud round-trip."""

    rule_id: str
    match_text: str
    action: ActionSpec
    once: bool = True
    ttl_sec: float = 15.0
    created_at: float = Field(default_factory=time.time)

    def is_expired(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return (now - self.created_at) > self.ttl_sec


class TacticalDecision(BaseModel):
    """Structured output returned by Layer 3 Fast Workers."""

    summary: str = ""
    actions: list[ActionSpec] = Field(default_factory=list)
    reflex_rules: list[ReflexRule] = Field(default_factory=list)
    escalate_to_planner: bool = False
    goal_completed: bool = False


class PlanSpec(BaseModel):
    """Structured plan returned by Layer 4 Deep Planner."""

    goal: str
    milestones: list[str] = Field(default_factory=list)
    current_step: str = ""
    reflex_rules: list[ReflexRule] = Field(default_factory=list)
    done_criteria: str = ""


@dataclass
class FrameRecord:
    """In-memory raw frame stored inside Layer 1 ring buffer."""

    seq: int
    timestamp: float
    image_rgb: Any  # numpy ndarray (H, W, 3) uint8
    change_ratio: float = 0.0
    dirty_rects: list[BBox] = field(default_factory=list)
