"""Main 4-layer event-driven orchestrator tying Perception, Reflex, Fast Pool, and Deep Planner."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from open_skydive.config import SkydiveConfig
from open_skydive.models import PlanSpec, TacticalDecision
from open_skydive.perception.stream import PerceptionStream
from open_skydive.runtime.executor import ActionExecutor, ExecutionResult
from open_skydive.runtime.reflex import ReflexRuntime
from open_skydive.runtime.safety import ApprovalGate, HumanOverrideMonitor
from open_skydive.workers.deep_planner import DeepPlanner
from open_skydive.workers.fast_pool import FastWorkerPool


@dataclass
class RunReport:
    goal: str
    completed: bool
    aborted: bool
    abort_reason: str = ""
    steps_executed: int = 0
    reflex_hits: int = 0
    avg_fps: float = 0.0
    plan: PlanSpec | None = None
    decisions: list[TacticalDecision] = field(default_factory=list)
    executions: list[ExecutionResult] = field(default_factory=list)


class SkydiveOrchestrator:
    """Coordinates all 4 layers without blocking the >=15 FPS local loop."""

    def __init__(
        self,
        config: SkydiveConfig,
        perception: PerceptionStream | None = None,
        fast_pool: FastWorkerPool | None = None,
        planner: DeepPlanner | None = None,
    ) -> None:
        self.config = config
        self.perception = perception or PerceptionStream(config.perception)
        self.override = HumanOverrideMonitor(config.safety)
        self.gate = ApprovalGate(config.safety)
        self.executor = ActionExecutor(config.safety, self.gate, self.override)
        self.reflex = ReflexRuntime(self.executor)
        self.fast_pool = fast_pool or FastWorkerPool(config.workers)
        self.planner = planner or DeepPlanner(config.workers)

    async def run_goal(
        self,
        goal: str,
        max_tactical_turns: int = 5,
        use_deep_planner: bool = True,
    ) -> RunReport:
        self.override.reset()
        self.override.start()
        self.perception.start()

        fps_samples: list[float] = []
        reflex_hits = 0
        decisions: list[TacticalDecision] = []
        recent_actions: list[str] = []
        plan: PlanSpec | None = None
        completed = False

        try:
            # Wait briefly for first frame from Layer 1
            deadline = time.perf_counter() + 3.0
            while self.perception.state.latest_delta is None and time.perf_counter() < deadline:
                await asyncio.sleep(0.02)

            initial_delta = self.perception.state.latest_delta
            if use_deep_planner:
                await self.planner.start()
                plan, _ = await self.planner.plan(goal=goal, delta=initial_delta, reason="initial_plan")
                if plan.reflex_rules:
                    self.reflex.register_many(plan.reflex_rules)

            await self.fast_pool.start()

            # Background Layer-2 reflex loop running at >= 15 FPS independently of cloud turns
            stop_reflex = asyncio.Event()

            async def reflex_loop() -> None:
                nonlocal reflex_hits
                last_ver = 0
                while not stop_reflex.is_set() and not self.override.is_aborted:
                    delta = self.perception.state.latest_delta
                    if delta is not None and self.perception.state.version > last_ver:
                        last_ver = self.perception.state.version
                        fps_samples.append(delta.fps)
                        hits = self.reflex.tick(delta)
                        if hits:
                            reflex_hits += len(hits)
                            for h in hits:
                                recent_actions.append(f"reflex:{h.detail}")
                    await asyncio.sleep(1.0 / max(15.0, self.config.perception.target_fps))

            reflex_task = asyncio.create_task(reflex_loop())

            try:
                last_cloud_seq = -1
                for turn in range(max_tactical_turns):
                    if self.override.is_aborted:
                        break
                    delta = self.perception.state.latest_delta
                    if delta is None:
                        await asyncio.sleep(0.05)
                        continue
                    fps_samples.append(delta.fps)

                    # Change-gate: avoid redundant cloud calls if screen hasn't changed after turn 0
                    if turn > 0 and delta.seq == last_cloud_seq:
                        await asyncio.sleep(0.1)
                        continue
                    last_cloud_seq = delta.seq

                    # Attach 2x2 Keyframe Strip when text signals are sparse (model-agnostic vision)
                    if (
                        self.config.workers.attach_keyframe_on_low_text
                        and len(delta.controls) < 3
                        and len(delta.ocr_spans) < 3
                    ):
                        strip = self.perception.export_keyframe_strip(f"strip_turn_{turn}.jpg")
                        delta = delta.model_copy(update={"keyframe_strip_path": strip})

                    decision, _ = await self.fast_pool.decide(
                        goal=goal,
                        delta=delta,
                        plan=plan,
                        recent_actions=recent_actions,
                    )
                    decisions.append(decision)

                    if decision.reflex_rules:
                        self.reflex.register_many(decision.reflex_rules)

                    for act in decision.actions:
                        if self.override.is_aborted:
                            break
                        res = self.executor.execute(act, delta=delta)
                        recent_actions.append(res.detail)

                    if decision.goal_completed:
                        completed = True
                        break

                    if decision.escalate_to_planner and use_deep_planner:
                        plan, _ = await self.planner.plan(
                            goal=goal,
                            delta=self.perception.state.latest_delta,
                            reason=f"escalation_turn_{turn}",
                            recent_actions=recent_actions,
                        )
                        if plan.reflex_rules:
                            self.reflex.register_many(plan.reflex_rules)
            finally:
                stop_reflex.set()
                await reflex_task
        finally:
            await self.fast_pool.stop()
            if use_deep_planner:
                await self.planner.stop()
            self.perception.stop()
            self.override.stop()

        avg_fps = sum(fps_samples) / len(fps_samples) if fps_samples else 0.0
        return RunReport(
            goal=goal,
            completed=completed,
            aborted=self.override.is_aborted,
            abort_reason=self.override.abort_reason,
            steps_executed=len(self.executor.history),
            reflex_hits=reflex_hits,
            avg_fps=avg_fps,
            plan=plan,
            decisions=decisions,
            executions=list(self.executor.history),
        )
