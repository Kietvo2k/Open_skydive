"""End-to-end 4-layer orchestrator test using fake capturer and stub workers."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from open_skydive.config import SkydiveConfig
from open_skydive.models import (
    ActionSpec,
    ActionType,
    BBox,
    OCRSpan,
    PlanSpec,
    ReflexRule,
    TacticalDecision,
)
from open_skydive.orchestrator import SkydiveOrchestrator
from open_skydive.perception.ocr import NullOCR
from open_skydive.perception.stream import PerceptionStream
from open_skydive.perception.uia import NullUIAExtractor


class FakeCapturer:
    backend_name = "fake"

    def __init__(self) -> None:
        self.count = 0

    def grab(self) -> np.ndarray:
        self.count += 1
        arr = np.zeros((180, 320, 3), dtype=np.uint8)
        arr[10:40, 10:60, :] = (self.count * 17) % 255
        return arr

    def close(self) -> None:
        pass


class FakeOCR(NullOCR):
    backend_name = "fake-ocr"

    def extract(self, rgb, regions=None):
        return [OCRSpan(text="Start Task", bbox=BBox(x=100, y=50, w=80, h=30))]


class FakePlanner:
    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def plan(self, goal, delta, reason="initial_plan", recent_actions=None):
        return (
            PlanSpec(
                goal=goal,
                milestones=["Click Start Task"],
                current_step="Click Start Task",
                reflex_rules=[
                    ReflexRule(
                        rule_id="auto-start",
                        match_text="Start Task",
                        action=ActionSpec(action=ActionType.CLICK),
                        once=True,
                    )
                ],
                done_criteria="Clicked",
            ),
            10.0,
        )


class FakeFastPool:
    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def decide(self, goal, delta, plan=None, recent_actions=None):
        await asyncio.sleep(0.2)
        return (
            TacticalDecision(
                summary="Done",
                actions=[ActionSpec(action=ActionType.NOOP, reason="already handled")],
                goal_completed=True,
            ),
            15.0,
        )


@pytest.mark.asyncio
async def test_orchestrator_runs_all_four_layers_smoothly():
    cfg = SkydiveConfig()
    cfg.perception.target_fps = 30.0
    cfg.perception.ocr_interval_sec = 0.05
    cfg.perception.enable_uia = False
    cfg.safety.dry_run = True
    cfg.safety.enable_human_override = False

    perception = PerceptionStream(
        cfg.perception,
        capturer=FakeCapturer(),
        uia=NullUIAExtractor(),
        ocr=FakeOCR(),
    )
    orch = SkydiveOrchestrator(
        cfg,
        perception=perception,
        fast_pool=FakeFastPool(),  # type: ignore[arg-type]
        planner=FakePlanner(),  # type: ignore[arg-type]
    )

    report = await orch.run_goal("Test 4-layer loop", max_tactical_turns=2, use_deep_planner=True)
    assert report.completed is True
    assert report.aborted is False
    assert report.avg_fps >= 15.0
    assert report.reflex_hits >= 1
    assert report.steps_executed >= 2
