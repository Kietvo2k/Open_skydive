"""Layer 4: Deep Planner & Verifier (gemini-4-neon-medium / high)."""

from __future__ import annotations

import json

from open_skydive.config import WorkerConfig
from open_skydive.models import PlanSpec, ScreenDelta
from open_skydive.workers.agy_client import AgyStreamWorker, extract_json_object
from open_skydive.workers.schemas import plan_spec_schema_str


class DeepPlanner:
    """Asynchronous high-reasoning planner invoked on goal start, escalation, or verification."""

    def __init__(self, config: WorkerConfig) -> None:
        self.config = config
        self._worker = AgyStreamWorker(
            model=config.deep_model,
            agy_executable=config.agy_executable,
            use_shared_server=config.use_shared_server,
            max_turns_before_recycle=max(5, config.max_turns_before_recycle // 2),
            turn_timeout_sec=max(45.0, config.turn_timeout_sec * 2),
            json_schema=plan_spec_schema_str(),
        )

    async def start(self) -> None:
        await self._worker.start()

    async def stop(self) -> None:
        await self._worker.stop()

    async def plan(
        self,
        goal: str,
        delta: ScreenDelta | None,
        reason: str = "initial_plan",
        recent_actions: list[str] | None = None,
    ) -> tuple[PlanSpec, float]:
        payload = {
            "role": "Layer-4 Deep Planner & Verifier",
            "reason": reason,
            "goal": goal,
            "recent_actions": (recent_actions or [])[-10:],
            "screen_state": delta.to_compact_prompt_dict() if delta else None,
            "instructions": (
                "Return ONLY a JSON object matching PlanSpec. "
                "Decompose the goal into clear milestones, set current_step, "
                "define done_criteria, and optionally provide ReflexRule triggers "
                "for Layer-2 local execution."
            ),
        }
        res = await self._worker.send(json.dumps(payload, ensure_ascii=False))
        if not res.ok:
            return (
                PlanSpec(
                    goal=goal,
                    milestones=[goal],
                    current_step=goal,
                    done_criteria="Verify goal visually",
                ),
                res.duration_ms,
            )
        try:
            parsed = extract_json_object(res.response)
            return PlanSpec.model_validate(parsed), res.duration_ms
        except Exception:
            return (
                PlanSpec(
                    goal=goal,
                    milestones=[goal],
                    current_step=goal,
                    done_criteria="Verify goal visually",
                ),
                res.duration_ms,
            )
