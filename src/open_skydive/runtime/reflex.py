"""Layer 2: Local Reflex Runtime evaluating micro-policies at >=15 FPS."""

from __future__ import annotations

import threading
import time

from open_skydive.models import ReflexRule, ScreenDelta
from open_skydive.runtime.executor import ActionExecutor, ExecutionResult


class ReflexRuntime:
    """Evaluates registered ReflexRules directly against Layer 1 SharedState.

    When a rule's `match_text` appears in either UIA controls or local OCR spans,
    the associated action fires locally in < 30 ms without waiting for a cloud LLM turn.
    """

    def __init__(self, executor: ActionExecutor) -> None:
        self.executor = executor
        self._lock = threading.RLock()
        self._rules: dict[str, ReflexRule] = {}

    def register(self, rule: ReflexRule) -> None:
        with self._lock:
            self._rules[rule.rule_id] = rule

    def register_many(self, rules: list[ReflexRule]) -> None:
        with self._lock:
            for rule in rules:
                self._rules[rule.rule_id] = rule

    def clear(self) -> None:
        with self._lock:
            self._rules.clear()

    def active_rules(self) -> list[ReflexRule]:
        now = time.time()
        with self._lock:
            expired = [rid for rid, r in self._rules.items() if r.is_expired(now)]
            for rid in expired:
                del self._rules[rid]
            return list(self._rules.values())

    def tick(self, delta: ScreenDelta) -> list[ExecutionResult]:
        """Evaluate all active rules against the latest ScreenDelta."""
        results: list[ExecutionResult] = []
        rules = self.active_rules()
        if not rules:
            return results

        for rule in rules:
            match_xy = self._find_match_xy(rule.match_text, delta)
            if match_xy is None:
                continue
            action = rule.action.model_copy(deep=True)
            if action.x is None and action.y is None and action.target_control_id is None:
                action.x, action.y = match_xy
            res = self.executor.execute(action, delta=delta)
            results.append(res)
            if rule.once:
                with self._lock:
                    self._rules.pop(rule.rule_id, None)
        return results

    @staticmethod
    def _find_match_xy(needle: str, delta: ScreenDelta) -> tuple[int, int] | None:
        target = needle.strip().lower()
        if not target:
            return None
        for ctrl in delta.controls:
            if target in ctrl.name.lower():
                return ctrl.bbox.center
        for span in delta.ocr_spans:
            if target in span.text.lower():
                return span.bbox.center
        return None
