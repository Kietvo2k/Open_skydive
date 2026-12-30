"""Layer 3: Pipelined Fast Workers (rate-limited, change-gated, gemini-4-hydrogen-low)."""

from __future__ import annotations

import asyncio
import json
import time
from collections import deque

from open_skydive.config import WorkerConfig
from open_skydive.models import PlanSpec, ScreenDelta, TacticalDecision
from open_skydive.workers.agy_client import AgyStreamWorker, extract_json_object
from open_skydive.workers.schemas import tactical_decision_schema_str


class TokenBucketRateLimiter:
    """Enforces both minimum inter-call spacing and per-minute cap to stay ToS/quota safe."""

    def __init__(self, min_interval_sec: float, max_per_minute: int) -> None:
        self.min_interval_sec = min_interval_sec
        self.max_per_minute = max_per_minute
        self._timestamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            while self._timestamps and (now - self._timestamps[0]) >= 60.0:
                self._timestamps.popleft()

            wait_sec = 0.0
            if self._timestamps:
                since_last = now - self._timestamps[-1]
                if since_last < self.min_interval_sec:
                    wait_sec = max(wait_sec, self.min_interval_sec - since_last)
            if len(self._timestamps) >= self.max_per_minute:
                oldest_expire = 60.0 - (now - self._timestamps[0])
                wait_sec = max(wait_sec, oldest_expire)

            if wait_sec > 0:
                await asyncio.sleep(wait_sec)
            self._timestamps.append(time.monotonic())


class FastWorkerPool:
    """Manages 2-3 warm `agy` stream-json workers for staggered tactical decisions."""

    def __init__(self, config: WorkerConfig) -> None:
        self.config = config
        self._limiter = TokenBucketRateLimiter(
            min_interval_sec=config.min_fast_call_interval_sec,
            max_per_minute=config.max_calls_per_minute,
        )
        schema = tactical_decision_schema_str()
        self._workers = [
            AgyStreamWorker(
                model=config.fast_model,
                agy_executable=config.agy_executable,
                use_shared_server=config.use_shared_server,
                max_turns_before_recycle=config.max_turns_before_recycle,
                turn_timeout_sec=config.turn_timeout_sec,
                json_schema=schema,
            )
            for _ in range(config.fast_pool_size)
        ]
        self._rr_index = 0

    async def start(self) -> None:
        await asyncio.gather(*(w.start() for w in self._workers))

    async def warmup(self) -> float:
        """Prime worker #0 so the `agy` process and prompt cache are hot before the first user goal."""
        await self.start()
        res = await self._workers[0].send(
            '{"role":"warmup","instructions":"Reply only with: {\\"summary\\":\\"ready\\",\\"actions\\":[],\\"reflex_rules\\":[],\\"escalate_to_planner\\":false,\\"goal_completed\\":false}"}'
        )
        return res.duration_ms

    async def stop(self) -> None:
        await asyncio.gather(*(w.stop() for w in self._workers))

    def _next_worker(self) -> AgyStreamWorker:
        worker = self._workers[self._rr_index % len(self._workers)]
        self._rr_index += 1
        return worker

    async def decide(
        self,
        goal: str,
        delta: ScreenDelta,
        plan: PlanSpec | None = None,
        recent_actions: list[str] | None = None,
    ) -> tuple[TacticalDecision, float]:
        """Request the next tactical action + optional local reflex rules."""
        await self._limiter.acquire()
        worker = self._next_worker()
        prompt = self._build_prompt(goal=goal, delta=delta, plan=plan, recent_actions=recent_actions)
        res = await worker.send(prompt)
        if not res.ok:
            return (
                TacticalDecision(
                    summary=f"Worker error: {res.error}",
                    escalate_to_planner=True,
                ),
                res.duration_ms,
            )
        try:
            parsed = extract_json_object(res.response)
            decision = TacticalDecision.model_validate(parsed)
        except Exception as exc:
            decision = TacticalDecision(
                summary=f"Invalid JSON from fast worker: {exc}",
                escalate_to_planner=True,
            )
        return decision, res.duration_ms

    @staticmethod
    def _build_prompt(
        goal: str,
        delta: ScreenDelta,
        plan: PlanSpec | None,
        recent_actions: list[str] | None,
    ) -> str:
        payload = {
            "role": "Layer-3 Fast Tactical Desktop Agent",
            "goal": goal,
            "current_plan_step": plan.current_step if plan else "",
            "recent_actions": (recent_actions or [])[-5:],
            "screen_state": delta.to_compact_prompt_dict(),
            "instructions": (
                "Return ONLY a JSON object matching TacticalDecision. "
                "Prefer target_control_id from controls[] or xy from ocr[]. "
                "If keyframe_strip is present and controls/ocr are sparse, inspect it with view_file if needed. "
                "If a predictable button/text will appear next, emit a ReflexRule so Layer-2 clicks it in <30ms. "
                "Set goal_completed=true as soon as the user's goal is visibly satisfied. "
                "Set escalate_to_planner=true if stuck. Never use destructive hotkeys."
            ),
        }
        return json.dumps(payload, ensure_ascii=False)
