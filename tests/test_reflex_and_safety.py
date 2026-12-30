"""Tests for Layer 2 safety gates, human override, and local reflex runtime."""

from __future__ import annotations

from open_skydive.config import SafetyConfig
from open_skydive.models import (
    ActionSpec,
    ActionType,
    BBox,
    OCRSpan,
    ReflexRule,
    RiskLevel,
    ScreenDelta,
)
from open_skydive.runtime.executor import ActionExecutor
from open_skydive.runtime.reflex import ReflexRuntime
from open_skydive.runtime.safety import ApprovalGate, HumanOverrideMonitor


def test_approval_gate_blocks_destructive_hotkey():
    cfg = SafetyConfig(dry_run=True)
    gate = ApprovalGate(cfg)
    ok, risk, _ = gate.check(ActionSpec(action=ActionType.HOTKEY, keys=["Alt", "F4"]))
    assert not ok
    assert risk == RiskLevel.BLOCKED


def test_approval_gate_requires_confirmation_for_risky_text():
    cfg = SafetyConfig(dry_run=True, require_approval_for_risky=True)
    gate_no_cb = ApprovalGate(cfg)
    ok, risk, _ = gate_no_cb.check(ActionSpec(action=ActionType.TYPE_TEXT, text="rm -rf /tmp/x"))
    assert not ok
    assert risk == RiskLevel.CONFIRM

    gate_approved = ApprovalGate(cfg, confirm_callback=lambda _: True)
    ok2, risk2, _ = gate_approved.check(ActionSpec(action=ActionType.TYPE_TEXT, text="rm -rf /tmp/x"))
    assert ok2
    assert risk2 == RiskLevel.CONFIRM


def test_human_override_halts_executor():
    cfg = SafetyConfig(dry_run=True, enable_human_override=False)
    override = HumanOverrideMonitor(cfg)
    gate = ApprovalGate(cfg)
    exe = ActionExecutor(cfg, gate, override)

    override.trigger_abort("Human moved mouse")
    res = exe.execute(ActionSpec(action=ActionType.CLICK, x=100, y=100))
    assert not res.ok
    assert "Aborted" in res.detail


def test_reflex_fires_locally_on_ocr_match():
    cfg = SafetyConfig(dry_run=True, enable_human_override=False)
    override = HumanOverrideMonitor(cfg)
    gate = ApprovalGate(cfg)
    exe = ActionExecutor(cfg, gate, override)
    reflex = ReflexRuntime(exe)

    reflex.register(
        ReflexRule(
            rule_id="click-continue",
            match_text="Continue",
            action=ActionSpec(action=ActionType.CLICK),
            once=True,
        )
    )
    delta = ScreenDelta(
        seq=1,
        ocr_spans=[OCRSpan(text="Click Continue Now", bbox=BBox(x=200, y=300, w=100, h=40))],
    )
    hits = reflex.tick(delta)
    assert len(hits) == 1
    assert hits[0].ok
    assert "(250,320)" in hits[0].detail
    assert reflex.active_rules() == []
