"""Always-on-top floating Desktop HUD inspired by OpenAI Skydive.

Features:
- Sleek dark floating bar (draggable, always-on-top, bottom-center default)
- Live FPS badge (DXGI/mss), active window indicator, worker status dot
- Pre-warmed `LiveSession` (Layer 1 >=15-30 FPS + Layer 2 Reflex + Layer 3 warm `agy` workers)
- Continuous command & mid-task steering bar (type a new instruction anytime)
- One-click Dry-Run / LIVE switch + red STOP (`Esc`) button
- Interactive Approval Dialog for risky actions + brief visual click target highlight ring
"""

from __future__ import annotations

import asyncio
import queue
import threading
import tkinter as tk
from tkinter import messagebox
from typing import Any

from open_skydive.config import SkydiveConfig
from open_skydive.models import ActionSpec
from open_skydive.orchestrator import LiveSession

HUD_WINDOW_TITLE = "Open_skydive HUD"


class SkydiveOverlayApp:
    """Tkinter floating overlay connected to an async `LiveSession` on a background event loop."""

    def __init__(self, config: SkydiveConfig, auto_warmup: bool = True) -> None:
        self.config = config
        self.auto_warmup = auto_warmup
        self._events: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._session: LiveSession | None = None

        self.root = tk.Tk()
        self.root.title(HUD_WINDOW_TITLE)
        self.root.configure(bg="#12141a")
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.95)
        self.root.resizable(True, False)

        # Position at bottom-center like Skydive floating bar
        w, h = 760, 235
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x = max(20, (sw - w) // 2)
        y = max(40, sh - h - 72)
        self.root.geometry(f"{w}x{h}+{x}+{y}")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        bg = "#12141a"
        panel = "#1b1f2a"
        fg = "#eef1f7"
        muted = "#94a3b8"

        # Header bar
        header = tk.Frame(self.root, bg=bg, padx=10, pady=6)
        header.pack(fill=tk.X)

        self._dot = tk.Label(header, text="●", fg="#f59e0b", bg=bg, font=("Segoe UI", 12, "bold"))
        self._dot.pack(side=tk.LEFT)

        self._status_var = tk.StringVar(value="Starting Open_skydive...")
        tk.Label(
            header,
            textvariable=self._status_var,
            fg=fg,
            bg=bg,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT, padx=(6, 12))

        self._fps_var = tk.StringVar(value="-- FPS")
        tk.Label(
            header,
            textvariable=self._fps_var,
            fg="#38bdf8",
            bg=panel,
            padx=8,
            pady=2,
            font=("Consolas", 9, "bold"),
        ).pack(side=tk.LEFT, padx=4)

        # Right-side controls: LIVE/DRY toggle + STOP
        self._stop_btn = tk.Button(
            header,
            text="STOP (Esc)",
            command=self._on_stop,
            bg="#dc2626",
            fg="#ffffff",
            activebackground="#b91c1c",
            relief=tk.FLAT,
            padx=10,
            pady=2,
            font=("Segoe UI", 9, "bold"),
        )
        self._stop_btn.pack(side=tk.RIGHT, padx=(6, 0))

        self._live_var = tk.BooleanVar(value=not self.config.safety.dry_run)
        self._mode_btn = tk.Button(
            header,
            text=self._mode_label(),
            command=self._toggle_live_mode,
            bg="#16a34a" if self._live_var.get() else "#334155",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=10,
            pady=2,
            font=("Segoe UI", 9, "bold"),
        )
        self._mode_btn.pack(side=tk.RIGHT, padx=4)

        # Target window subtitle
        sub = tk.Frame(self.root, bg=bg, padx=12)
        sub.pack(fill=tk.X)
        self._win_var = tk.StringVar(value="Window: (waiting for frame...)")
        tk.Label(
            sub,
            textvariable=self._win_var,
            fg=muted,
            bg=bg,
            anchor="w",
            font=("Segoe UI", 8),
        ).pack(fill=tk.X)

        # Live Action Feed
        feed_frame = tk.Frame(self.root, bg=panel, padx=8, pady=6)
        feed_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        self._feed = tk.Text(
            feed_frame,
            height=6,
            bg=panel,
            fg=fg,
            insertbackground=fg,
            relief=tk.FLAT,
            font=("Consolas", 9),
            wrap=tk.WORD,
            state=tk.DISABLED,
        )
        self._feed.pack(fill=tk.BOTH, expand=True)

        # Command / Steering input bar
        bar = tk.Frame(self.root, bg=bg, padx=10, pady=8)
        bar.pack(fill=tk.X)

        self._input_var = tk.StringVar()
        self._entry = tk.Entry(
            bar,
            textvariable=self._input_var,
            bg=panel,
            fg=fg,
            insertbackground=fg,
            relief=tk.FLAT,
            font=("Segoe UI", 10),
        )
        self._entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6, padx=(0, 8))
        self._entry.bind("<Return>", lambda _e: self._on_submit())
        self._entry.focus_set()

        tk.Button(
            bar,
            text="Run / Steer",
            command=self._on_submit,
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            relief=tk.FLAT,
            padx=14,
            pady=5,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.RIGHT)

    def _mode_label(self) -> str:
        return "LIVE INPUT" if self._live_var.get() else "DRY-RUN"

    def _toggle_live_mode(self) -> None:
        is_live = not self._live_var.get()
        self._live_var.set(is_live)
        self._mode_btn.configure(
            text=self._mode_label(),
            bg="#16a34a" if is_live else "#334155",
        )
        if self._session is not None:
            self._session.set_dry_run(not is_live)
        self._append_feed(f"[mode] Switched to {self._mode_label()}")

    def _append_feed(self, line: str) -> None:
        self._feed.configure(state=tk.NORMAL)
        self._feed.insert(tk.END, line + "\n")
        self._feed.see(tk.END)
        self._feed.configure(state=tk.DISABLED)

    def _confirm_action_from_worker(self, action: ActionSpec) -> bool:
        """Thread-safe modal confirmation requested by Layer 2 ApprovalGate."""
        done = threading.Event()
        approved = [False]

        def ask() -> None:
            approved[0] = messagebox.askyesno(
                "Open_skydive Safety Approval",
                f"Allow risky action?\n\nAction: {action.action.value}\nText: {action.text}\nKeys: {action.keys}\nReason: {action.reason}",
                parent=self.root,
            )
            done.set()

        self.root.after(0, ask)
        done.wait(timeout=60.0)
        return approved[0]

    def _show_click_ring(self, action: ActionSpec, x: int | None, y: int | None) -> None:
        """Paint a brief translucent target highlight ring at (x, y) right before clicking."""
        if x is None or y is None:
            return

        def paint() -> None:
            ring = tk.Toplevel(self.root)
            ring.overrideredirect(True)
            ring.attributes("-topmost", True)
            ring.attributes("-alpha", 0.75)
            size = 44
            ring.geometry(f"{size}x{size}+{x - size // 2}+{y - size // 2}")
            canvas = tk.Canvas(ring, width=size, height=size, bg="#000001", highlightthickness=0)
            canvas.pack()
            try:
                ring.wm_attributes("-transparentcolor", "#000001")
            except Exception:
                pass
            canvas.create_oval(4, 4, size - 4, size - 4, outline="#38bdf8", width=4)
            ring.after(260, ring.destroy)

        self.root.after(0, paint)

    def _on_submit(self) -> None:
        goal = self._input_var.get().strip()
        if not goal or self._loop is None or self._session is None:
            return
        self._input_var.set("")
        self._append_feed(f">>> {goal}")
        asyncio.run_coroutine_threadsafe(self._submit_coro(goal), self._loop)

    async def _submit_coro(self, goal: str) -> None:
        assert self._session is not None
        self._session.submit_goal(goal=goal, max_turns=8, use_deep_planner=False)

    def _on_stop(self) -> None:
        if self._session is not None:
            self._session.override.trigger_abort("STOP button clicked")
            self._session.cancel_goal("Stopped by user")
        self._append_feed("[STOP] All actions cancelled.")

    def _start_backend_thread(self) -> None:
        def runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            self._session = LiveSession(
                self.config,
                on_event=lambda ev, data: self._events.put((ev, data)),
                confirm_callback=self._confirm_action_from_worker,
                before_action_callback=self._show_click_ring,
            )
            loop.create_task(self._session.start(warmup_worker=self.auto_warmup))
            loop.run_forever()

        self._loop_thread = threading.Thread(target=runner, name="skydive-loop", daemon=True)
        self._loop_thread.start()

    def _poll_events(self) -> None:
        try:
            while True:
                ev, data = self._events.get_nowait()
                if ev == "telemetry":
                    self._fps_var.set(f"{data['backend'].upper()} {data['fps']:.1f} FPS")
                    win = data.get("active_window") or "(desktop)"
                    self._win_var.set(
                        f"Window: {win[:72]}  |  UIA:{data['controls']}  OCR:{data['ocr']}"
                    )
                    if data.get("aborted"):
                        self._dot.configure(fg="#ef4444")
                        self._status_var.set(f"Aborted: {data.get('abort_reason', '')}")
                elif ev == "status":
                    state = data.get("state", "idle")
                    colors = {
                        "warming_up": "#f59e0b",
                        "ready": "#22c55e",
                        "acting": "#38bdf8",
                        "aborted": "#ef4444",
                        "error": "#ef4444",
                        "idle": "#94a3b8",
                    }
                    self._dot.configure(fg=colors.get(state, "#94a3b8"))
                    self._status_var.set(str(data.get("message", state)))
                elif ev == "decision":
                    self._append_feed(
                        f"[Fast #{data['turn']} · {data['ms']:.0f}ms] {data['summary']}"
                    )
                elif ev == "action":
                    tag = "OK" if data["ok"] else "BLOCKED"
                    self._append_feed(f"  [{data['source']}:{tag}] {data['detail']}")
                elif ev == "log":
                    self._append_feed(str(data.get("text", "")))
        except queue.Empty:
            pass
        self.root.after(60, self._poll_events)

    def _on_close(self) -> None:
        if self._loop is not None and self._session is not None:
            fut = asyncio.run_coroutine_threadsafe(self._session.stop(), self._loop)
            try:
                fut.result(timeout=3.0)
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)
        self.root.destroy()

    def run(self) -> None:
        self._start_backend_thread()
        self.root.after(60, self._poll_events)
        self.root.mainloop()


def launch_overlay(live: bool = False, no_warmup: bool = False) -> None:
    cfg = SkydiveConfig()
    cfg.perception.target_fps = 25.0
    cfg.safety.dry_run = not live
    app = SkydiveOverlayApp(cfg, auto_warmup=not no_warmup)
    app.run()
