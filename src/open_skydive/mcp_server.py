"""Official MCP stdio server exposing Open_skydive Layer 1 & Layer 2 to any AI agent."""

from __future__ import annotations

import json
import time

from open_skydive.config import SkydiveConfig
from open_skydive.models import ActionSpec, ReflexRule
from open_skydive.perception.stream import PerceptionStream
from open_skydive.runtime.executor import ActionExecutor
from open_skydive.runtime.reflex import ReflexRuntime
from open_skydive.runtime.safety import ApprovalGate, HumanOverrideMonitor


def run_mcp_server(dry_run: bool = True) -> None:
    """Start the FastMCP stdio server so Antigravity / Claude / Codex can control the desktop."""
    from mcp.server.fastmcp import FastMCP

    cfg = SkydiveConfig()
    cfg.safety.dry_run = dry_run
    perception = PerceptionStream(cfg.perception)
    override = HumanOverrideMonitor(cfg.safety)
    gate = ApprovalGate(cfg.safety)
    executor = ActionExecutor(cfg.safety, gate, override)
    reflex = ReflexRuntime(executor)

    perception.start()
    override.start()

    mcp = FastMCP("open-skydive")

    @mcp.tool()
    def get_screen_state() -> str:
        """Return compact Delta JSON (FPS, active window, UIA controls, dirty-rect OCR)."""
        delta = perception.state.latest_delta
        if delta is None:
            return json.dumps({"status": "warming_up"})
        return json.dumps(delta.to_compact_prompt_dict(), ensure_ascii=False)

    @mcp.tool()
    def export_keyframe_strip() -> str:
        """Export a 2x2 timestamped keyframe strip JPEG for image-only or multimodal agents."""
        path = perception.export_keyframe_strip(f"mcp_strip_{int(time.time())}.jpg")
        return json.dumps({"keyframe_strip_path": path})

    @mcp.tool()
    def execute_action(action_json: str) -> str:
        """Execute a typed ActionSpec JSON through Layer 2 safety & approval gates."""
        spec = ActionSpec.model_validate_json(action_json)
        res = executor.execute(spec, delta=perception.state.latest_delta)
        return json.dumps(
            {
                "ok": res.ok,
                "dry_run": res.dry_run,
                "detail": res.detail,
                "elapsed_ms": round(res.elapsed_ms, 2),
            },
            ensure_ascii=False,
        )

    @mcp.tool()
    def register_reflex_rule(rule_json: str) -> str:
        """Register a local Layer 2 ReflexRule that fires in <30ms when text appears."""
        rule = ReflexRule.model_validate_json(rule_json)
        reflex.register(rule)
        return json.dumps({"registered": rule.rule_id, "active_count": len(reflex.active_rules())})

    @mcp.tool()
    def safety_status() -> str:
        """Check human-override abort state and active reflex rules."""
        return json.dumps(
            {
                "aborted": override.is_aborted,
                "abort_reason": override.abort_reason,
                "dry_run": cfg.safety.dry_run,
                "active_reflex_rules": [r.rule_id for r in reflex.active_rules()],
            },
            ensure_ascii=False,
        )

    try:
        mcp.run(transport="stdio")
    finally:
        perception.stop()
        override.stop()
