"""Typed configuration for Open_skydive."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class PerceptionConfig(BaseModel):
    """Layer 1 local perception settings."""

    target_fps: float = Field(default=20.0, ge=15.0, le=60.0)
    monitor_index: int = Field(default=1, ge=0)
    prefer_dxcam: bool = True
    diff_downscale_width: int = Field(default=320, ge=64, le=640)
    diff_pixel_threshold: int = Field(default=18, ge=1, le=255)
    min_change_ratio: float = Field(default=0.004, ge=0.0, le=1.0)
    uia_interval_sec: float = Field(default=0.35, ge=0.05, le=5.0)
    ocr_interval_sec: float = Field(default=0.25, ge=0.05, le=5.0)
    enable_uia: bool = True
    enable_ocr: bool = True
    ring_buffer_size: int = Field(default=30, ge=4, le=120)
    keyframe_strip_count: int = Field(default=4, ge=1, le=4)
    keyframe_tile_width: int = Field(default=640, ge=160, le=1280)
    artifact_dir: Path = Field(default_factory=lambda: Path(".open_skydive_cache"))


class SafetyConfig(BaseModel):
    """Layer 2 safety, human-override, and approval settings."""

    dry_run: bool = True
    enable_human_override: bool = True
    human_mouse_move_threshold_px: int = Field(default=45, ge=10, le=500)
    kill_switch_key: str = "esc"
    require_approval_for_risky: bool = True
    blocked_hotkeys: list[str] = Field(
        default_factory=lambda: ["alt+f4", "ctrl+alt+del", "shift+delete"]
    )


class WorkerConfig(BaseModel):
    """Layer 3 & Layer 4 official `agy` CLI worker settings."""

    agy_executable: str = "agy"
    fast_model: str = "gemini-4-hydrogen-low"
    deep_model: str = "gemini-4-neon-medium"
    fast_pool_size: int = Field(default=2, ge=1, le=4)
    min_fast_call_interval_sec: float = Field(default=1.0, ge=0.25, le=30.0)
    max_calls_per_minute: int = Field(default=30, ge=1, le=60)
    max_turns_before_recycle: int = Field(default=20, ge=3, le=100)
    turn_timeout_sec: float = Field(default=30.0, ge=5.0, le=180.0)
    use_shared_server: bool = False
    attach_keyframe_on_low_text: bool = True


class SkydiveConfig(BaseModel):
    """Root application configuration."""

    perception: PerceptionConfig = Field(default_factory=PerceptionConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    workers: WorkerConfig = Field(default_factory=WorkerConfig)
