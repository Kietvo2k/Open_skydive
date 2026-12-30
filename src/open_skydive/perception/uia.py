"""Windows UI Automation (UIA) snapshot extractor for the focused window."""

from __future__ import annotations

from typing import Protocol

from open_skydive.models import BBox, UIControl


class UIAExtractor(Protocol):
    """Protocol for UI tree extraction."""

    def snapshot(self, max_controls: int = 40) -> tuple[str, list[UIControl]]: ...


class NullUIAExtractor:
    """Fallback when UIA is disabled or unavailable on the OS."""

    def snapshot(self, max_controls: int = 40) -> tuple[str, list[UIControl]]:
        return "", []


class WindowsUIAExtractor:
    """Lightweight Windows UIA extractor reading interactive controls from the focused window."""

    _INTERACTIVE_TYPES = {
        "ButtonControl",
        "EditControl",
        "HyperlinkControl",
        "MenuItemControl",
        "TabItemControl",
        "CheckBoxControl",
        "RadioButtonControl",
        "ComboBoxControl",
        "ListItemControl",
        "TreeItemControl",
    }

    def __init__(self, max_depth: int = 4) -> None:
        import uiautomation as auto  # noqa: F401

        self._max_depth = max_depth

    def snapshot(self, max_controls: int = 40) -> tuple[str, list[UIControl]]:
        import uiautomation as auto

        controls: list[UIControl] = []
        title = ""
        try:
            with auto.UIAutomationInitializerInThread():
                win = auto.GetForegroundControl()
                if win is None:
                    return "", []
                title = (win.Name or "").strip()
                # Skip our own floating HUD so the agent keeps observing the target app
                if title == "Open_skydive HUD":
                    return title, []
                stack: list[tuple[object, int]] = [(win, 0)]
                next_id = 1
                while stack and len(controls) < max_controls:
                    node, depth = stack.pop()
                    ctype = getattr(node, "ControlTypeName", "")
                    name = (getattr(node, "Name", "") or "").strip()
                    if ctype in self._INTERACTIVE_TYPES and name:
                        rect = getattr(node, "BoundingRectangle", None)
                        if rect is not None:
                            w = int(rect.right - rect.left)
                            h = int(rect.bottom - rect.top)
                            if w > 2 and h > 2:
                                controls.append(
                                    UIControl(
                                        id=next_id,
                                        name=name,
                                        control_type=ctype.replace("Control", ""),
                                        bbox=BBox(x=int(rect.left), y=int(rect.top), w=w, h=h),
                                        enabled=bool(getattr(node, "IsEnabled", True)),
                                    )
                                )
                                next_id += 1
                    if depth < self._max_depth:
                        try:
                            children = node.GetChildren() or []
                        except Exception:
                            children = []
                        for child in reversed(children[:32]):
                            stack.append((child, depth + 1))
        except Exception:
            return title, controls
        return title, controls


def create_uia_extractor(enabled: bool = True) -> UIAExtractor:
    """Create Windows UIA extractor when available, else null extractor."""
    if not enabled:
        return NullUIAExtractor()
    try:
        return WindowsUIAExtractor()
    except Exception:
        return NullUIAExtractor()
