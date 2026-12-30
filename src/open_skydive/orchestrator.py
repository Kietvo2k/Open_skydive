"""Main 4-layer event-driven orchestrator tying Perception, Reflex, Fast Pool, and Deep Planner."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from open_skydive.config import SkydiveConfig
from open_skydive.models import ActionSpec, PlanSpec, TacticalDecision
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


class LiveSession:
    """Persistent Skydive-style desktop session with pre-warmed workers and real-time steering.

    Unlike one-shot `SkydiveOrchestrator.run_goal()`, `LiveSession` keeps Layer 1 (>=15-30 FPS
    perception), Layer 2 (reflex + human-override), and Layer 3 (pre-warmed `agy` workers)
    alive continuously so users can issue commands and steer mid-task like OpenAI Skydive.
    """

    def __init__(
        self,
        config: SkydiveConfig,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        confirm_callback: Callable[[ActionSpec], bool] | None = None,
        before_action_callback: Callable[[ActionSpec, int | None, int | None], None] | None = None,
    ) -> None:
        self.config = config
        self._on_event = on_event or (lambda _ev, _data: None)
        self._before_action = before_action_callback

        self.perception = PerceptionStream(config.perception)
        self.override = HumanOverrideMonitor(config.safety)
        self.gate = ApprovalGate(config.safety, confirm_callback=confirm_callback)
        self.executor = ActionExecutor(config.safety, self.gate, self.override)
        self.reflex = ReflexRuntime(self.executor)
        self.fast_pool = FastWorkerPool(config.workers)
        self.planner = DeepPlanner(config.workers)

        self._started = False
        self._reflex_task: asyncio.Task[None] | None = None
        self._goal_task: asyncio.Task[None] | None = None
        self._stop_session = asyncio.Event()
        self._cancel_goal = asyncio.Event()
        self._recent_actions: list[str] = []

    def _emit(self, event: str, **data: Any) -> None:
        try:
            self._on_event(event, data)
        except Exception:
            pass

    def set_dry_run(self, dry_run: bool) -> None:
        self.config.safety.dry_run = dry_run
        self._emit("mode", dry_run=dry_run)

    async def start(self, warmup_worker: bool = True) -> None:
        if self._started:
            return
        self._stop_session.clear()
        self.override.reset()
        self.override.start()
        self.perception.start()
        self._emit(
            "status",
            state="warming_up",
            message=f"Starting Layer 1 ({self.perception.backend_name}) & warming agy worker...",
        )

        self._reflex_task = asyncio.create_task(self._reflex_loop())
        await self.fast_pool.start()
        if warmup_worker:
            warm_ms = await self.fast_pool.warmup()
            self._emit("status", state="ready", message=f"Ready (worker warmed in {warm_ms:.0f} ms)")
        else:
            self._emit("status", state="ready", message="Ready")
        self._started = True

    async def stop(self) -> None:
        self._stop_session.set()
        self.cancel_goal("Session shutting down")
        if self._goal_task is not None:
            try:
                await asyncio.wait_for(self._goal_task, timeout=2.0)
            except Exception:
                self._goal_task.cancel()
        if self._reflex_task is not None:
            try:
                await asyncio.wait_for(self._reflex_task, timeout=2.0)
            except Exception:
                self._reflex_task.cancel()
        await self.fast_pool.stop()
        await self.planner.stop()
        self.perception.stop()
        self.override.stop()
        self._started = False

    def cancel_goal(self, reason: str = "Stopped by user") -> None:
        self._cancel_goal.set()
        self.reflex.clear()
        self._emit("status", state="idle", message=reason)

    def submit_goal(
        self,
        goal: str,
        max_turns: int = 8,
        use_deep_planner: bool = False,
    ) -> asyncio.Task[None]:
        """Start a new goal or steer/replace an in-flight goal immediately."""
        if self._goal_task is not None and not self._goal_task.done():
            self._cancel_goal.set()
            self._goal_task.cancel()
            self.reflex.clear()
            self._emit("log", text=f"Steering -> {goal}")

        self.override.reset()
        self._cancel_goal.clear()
        self._goal_task = asyncio.create_task(
            self._run_goal_loop(goal=goal, max_turns=max_turns, use_deep_planner=use_deep_planner)
        )
        return self._goal_task

    async def _reflex_loop(self) -> None:
        last_ver = 0
        last_hud_emit = 0.0
        while not self._stop_session.is_set():
            delta = self.perception.state.latest_delta
            if delta is not None and self.perception.state.version > last_ver:
                last_ver = self.perception.state.version
                now = time.perf_counter()
                if now - last_hud_emit >= 0.2:
                    self._emit(
                        "telemetry",
                        fps=round(delta.fps, 1),
                        backend=self.perception.backend_name,
                        active_window=delta.active_window,
                        controls=len(delta.controls),
                        ocr=len(delta.ocr_spans),
                        aborted=self.override.is_aborted,
                        abort_reason=self.override.abort_reason,
                    )
                    last_hud_emit = now

                if not self.override.is_aborted:
                    hits = self.reflex.tick(delta)
                    for hit in hits:
                        self._recent_actions.append(f"reflex:{hit.detail}")
                        self._emit("action", source="reflex", ok=hit.ok, detail=hit.detail, ms=hit.elapsed_ms)
            await asyncio.sleep(1.0 / max(15.0, self.config.perception.target_fps))

    async def _run_goal_loop(self, goal: str, max_turns: int, use_deep_planner: bool) -> None:
        self._emit("status", state="acting", message=f"Goal: {goal}")
        plan: PlanSpec | None = None
        try:
            if use_deep_planner:
                await self.planner.start()
                plan, p_ms = await self.planner.plan(
                    goal=goal,
                    delta=self.perception.state.latest_delta,
                    reason="initial_plan",
                    recent_actions=self._recent_actions,
                )
                self._emit("log", text=f"[Planner {p_ms:.0f}ms] {plan.current_step}")
                if plan.reflex_rules:
                    self.reflex.register_many(plan.reflex_rules)

            for turn in range(max_turns):
                if self._cancel_goal.is_set() or self._stop_session.is_set():
                    return
                if self.override.is_aborted:
                    self._emit("status", state="aborted", message=self.override.abort_reason)
                    return

                delta = self.perception.state.latest_delta
                if delta is None:
                    await asyncio.sleep(0.05)
                    continue

                if (
                    self.config.workers.attach_keyframe_on_low_text
                    and len(delta.controls) < 3
                    and len(delta.ocr_spans) < 3
                ):
                    strip = self.perception.export_keyframe_strip(f"live_strip_{turn}.jpg")
                    delta = delta.model_copy(update={"keyframe_strip_path": strip})

                decision, d_ms = await self.fast_pool.decide(
                    goal=goal,
                    delta=delta,
                    plan=plan,
                    recent_actions=self._recent_actions,
                )
                if self._cancel_goal.is_set() or self.override.is_aborted:
                    if self.override.is_aborted:
                        self._emit("status", state="aborted", message=self.override.abort_reason)
                    return

                self._emit(
                    "decision",
                    turn=turn + 1,
                    ms=round(d_ms, 0),
                    summary=decision.summary,
                    actions=len(decision.actions),
                    completed=decision.goal_completed,
                )

                if decision.reflex_rules:
                    self.reflex.register_many(decision.reflex_rules)

                for act in decision.actions:
                    if self._cancel_goal.is_set() or self.override.is_aborted:
                        break
                    x, y = self.executor._resolve_xy(act, delta)
                    if self._before_action is not None:
                        self._before_action(act, x, y)
                    res = self.executor.execute(act, delta=delta)
                    self._recent_actions.append(res.detail)
                    self._emit("action", source="fast", ok=res.ok, detail=res.detail, ms=round(res.elapsed_ms, 1))

                if decision.goal_completed:
                    self._emit("status", state="ready", message=f"Done: {decision.summary[:80]}")
                    return

                if decision.escalate_to_planner:
                    await self.planner.start()
                    plan, p_ms = await self.planner.plan(
                        goal=goal,
                        delta=self.perception.state.latest_delta,
                        reason=f"escalation_turn_{turn}",
                        recent_actions=self._recent_actions,
                    )
                    self._emit("log", text=f"[Planner {p_ms:.0f}ms] {plan.current_step}")

                await asyncio.sleep(0.25)

            self._emit("status", state="ready", message=f"Finished {max_turns} turns (ready for next command)")
        except asyncio.CancelledError:
            return
        except Exception as exc:
            self._emit("status", state="error", message=f"Error: {exc}")
