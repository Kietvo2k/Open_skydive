"""OS mouse/keyboard action executor with dry-run mode and safety checks."""

from __future__ import annotations

import time
from dataclasses import dataclass

from open_skydive.config import SafetyConfig
from open_skydive.models import ActionSpec, ActionType, ScreenDelta
from open_skydive.runtime.safety import ApprovalGate, HumanOverrideMonitor


@dataclass
class ExecutionResult:
    ok: bool
    action: ActionSpec
    dry_run: bool
    detail: str
    elapsed_ms: float


class ActionExecutor:
    """Executes ActionSpec safely against the OS or logs them in dry-run mode."""

    def __init__(
        self,
        config: SafetyConfig,
        gate: ApprovalGate,
        override: HumanOverrideMonitor,
    ) -> None:
        self.config = config
        self.gate = gate
        self.override = override
        self.history: list[ExecutionResult] = []

    def _resolve_xy(self, action: ActionSpec, delta: ScreenDelta | None) -> tuple[int | None, int | None]:
        if action.x is not None and action.y is not None:
            return action.x, action.y
        if action.target_control_id is not None and delta is not None:
            for ctrl in delta.controls:
                if ctrl.id == action.target_control_id:
                    return ctrl.bbox.center
        return None, None

    def execute(self, action: ActionSpec, delta: ScreenDelta | None = None) -> ExecutionResult:
        t0 = time.perf_counter()
        if self.override.is_aborted:
            res = ExecutionResult(
                ok=False,
                action=action,
                dry_run=self.config.dry_run,
                detail=f"Aborted: {self.override.abort_reason}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.history.append(res)
            return res

        allowed, _, reason = self.gate.check(action)
        if not allowed:
            res = ExecutionResult(
                ok=False,
                action=action,
                dry_run=self.config.dry_run,
                detail=reason,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.history.append(res)
            return res

        x, y = self._resolve_xy(action, delta)

        if self.config.dry_run or action.action == ActionType.NOOP:
            detail = f"[dry-run] {action.action.value} xy=({x},{y}) text={action.text!r} keys={action.keys}"
            res = ExecutionResult(
                ok=True,
                action=action,
                dry_run=True,
                detail=detail,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.history.append(res)
            return res

        import pyautogui

        pyautogui.FAILSAFE = True
        try:
            if action.action in (
                ActionType.CLICK,
                ActionType.DOUBLE_CLICK,
                ActionType.RIGHT_CLICK,
                ActionType.MOVE,
            ):
                if x is None or y is None:
                    raise ValueError("Mouse action missing coordinates and unresolved target_control_id")
                self.override.mark_agent_mouse_motion(0.25)
                if action.action == ActionType.MOVE:
                    pyautogui.moveTo(x, y, duration=0.05)
                elif action.action == ActionType.CLICK:
                    pyautogui.click(x, y)
                elif action.action == ActionType.DOUBLE_CLICK:
                    pyautogui.doubleClick(x, y)
                elif action.action == ActionType.RIGHT_CLICK:
                    pyautogui.rightClick(x, y)
            elif action.action == ActionType.TYPE_TEXT:
                pyautogui.write(action.text or "", interval=0.01)
            elif action.action == ActionType.HOTKEY:
                if action.keys:
                    pyautogui.hotkey(*action.keys)
            elif action.action == ActionType.SCROLL:
                pyautogui.scroll(action.scroll_dy)
            elif action.action == ActionType.WAIT:
                time.sleep(max(0.0, action.wait_ms / 1000.0))

            res = ExecutionResult(
                ok=True,
                action=action,
                dry_run=False,
                detail=f"Executed {action.action.value} xy=({x},{y})",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            res = ExecutionResult(
                ok=False,
                action=action,
                dry_run=False,
                detail=f"Execution error: {exc}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        self.history.append(res)
        return res
