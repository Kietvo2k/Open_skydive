"""CLI entrypoints for Open_skydive: doctor, bench-fps, bench-agy, run, mcp."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import time

from open_skydive.config import SkydiveConfig
from open_skydive.orchestrator import SkydiveOrchestrator
from open_skydive.perception.stream import PerceptionStream
from open_skydive.workers.agy_client import AgyStreamWorker


def _cmd_doctor() -> int:
    agy_path = shutil.which("agy")
    print(f"agy CLI: {agy_path or 'NOT FOUND'}")
    if agy_path:
        status = subprocess.run(
            ["agy", "login", "--status"], check=False, capture_output=True, text=True
        )
        print(f"agy auth: {(status.stdout or status.stderr).strip()}")
        srv = subprocess.run(
            ["agy", "server", "status"], check=False, capture_output=True, text=True
        )
        print(f"agy server: {(srv.stdout or srv.stderr).strip()}")

    for pkg in ("numpy", "PIL", "mss", "dxcam", "uiautomation", "rapidocr_onnxruntime", "mcp"):
        try:
            __import__(pkg)
            print(f"pkg {pkg}: OK")
        except Exception:
            print(f"pkg {pkg}: missing")
    return 0


def _cmd_bench_fps(seconds: float, target_fps: float, enable_ocr: bool, enable_uia: bool) -> int:
    cfg = SkydiveConfig()
    cfg.perception.target_fps = target_fps
    cfg.perception.enable_ocr = enable_ocr
    cfg.perception.enable_uia = enable_uia

    stream = PerceptionStream(cfg.perception)
    stream.start()
    t0 = time.perf_counter()
    samples: list[tuple[float, float]] = []
    last_seq = 0
    try:
        while (time.perf_counter() - t0) < seconds:
            delta = stream.state.latest_delta
            if delta is not None and delta.seq > last_seq:
                last_seq = delta.seq
                samples.append((delta.fps, delta.capture_ms))
            time.sleep(0.01)
        strip_path = stream.export_keyframe_strip("bench_strip.jpg")
    finally:
        stream.stop()

    elapsed = max(1e-6, time.perf_counter() - t0)
    real_fps = last_seq / elapsed
    avg_cap_ms = sum(c for _, c in samples) / max(1, len(samples))
    print(
        json.dumps(
            {
                "capture_backend": stream.backend_name,
                "ocr_backend": stream.ocr_backend_name,
                "elapsed_sec": round(elapsed, 2),
                "total_frames": last_seq,
                "sustained_fps": round(real_fps, 2),
                "avg_capture_plus_diff_ms": round(avg_cap_ms, 2),
                "target_met_15fps": real_fps >= 15.0,
                "keyframe_strip": strip_path,
            },
            indent=2,
        )
    )
    return 0 if real_fps >= 15.0 else 1


async def _cmd_bench_agy(model: str, turns: int) -> int:
    worker = AgyStreamWorker(model=model)
    results = []
    try:
        await worker.start()
        for i in range(1, turns + 1):
            res = await worker.send(f"Reply only with: PONG_{i}")
            results.append(
                {
                    "turn": i,
                    "ok": res.ok,
                    "duration_ms": round(res.duration_ms, 1),
                    "response": res.response.strip(),
                    "usage": res.usage,
                    "error": res.error,
                }
            )
    finally:
        await worker.stop()
    print(json.dumps({"model": model, "turns": results}, indent=2, ensure_ascii=False))
    return 0 if all(r["ok"] for r in results) else 1


async def _cmd_run(goal: str, dry_run: bool, max_turns: int, no_planner: bool) -> int:
    cfg = SkydiveConfig()
    cfg.safety.dry_run = dry_run
    orch = SkydiveOrchestrator(cfg)
    report = await orch.run_goal(
        goal=goal,
        max_tactical_turns=max_turns,
        use_deep_planner=not no_planner,
    )
    print(
        json.dumps(
            {
                "goal": report.goal,
                "completed": report.completed,
                "aborted": report.aborted,
                "abort_reason": report.abort_reason,
                "avg_fps": round(report.avg_fps, 2),
                "steps_executed": report.steps_executed,
                "reflex_hits": report.reflex_hits,
                "decisions": [d.model_dump() for d in report.decisions],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="open-skydive", description="4-layer real-time desktop agent")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Check agy CLI auth, server, and local backends")

    p_fps = sub.add_parser("bench-fps", help="Benchmark Layer 1 local perception FPS")
    p_fps.add_argument("--seconds", type=float, default=4.0)
    p_fps.add_argument("--target-fps", type=float, default=20.0)
    p_fps.add_argument("--no-ocr", action="store_true")
    p_fps.add_argument("--no-uia", action="store_true")

    p_agy = sub.add_parser("bench-agy", help="Benchmark persistent agy stream-json worker latency")
    p_agy.add_argument("--model", type=str, default="gemini-4-hydrogen-low")
    p_agy.add_argument("--turns", type=int, default=2)

    p_run = sub.add_parser("run", help="Run 4-layer orchestrator for a goal")
    p_run.add_argument("--goal", type=str, required=True)
    p_run.add_argument("--live", action="store_true", help="Disable dry-run and send real OS input")
    p_run.add_argument("--max-turns", type=int, default=3)
    p_run.add_argument("--no-planner", action="store_true")

    p_mcp = sub.add_parser("mcp", help="Run official MCP stdio server")
    p_mcp.add_argument("--live", action="store_true", help="Disable dry-run and send real OS input")

    p_app = sub.add_parser("app", help="Launch always-on-top Skydive Desktop Overlay HUD")
    p_app.add_argument("--live", action="store_true", help="Start in LIVE input mode (default dry-run)")
    p_app.add_argument("--no-warmup", action="store_true", help="Skip initial agy worker pre-warming")

    args = parser.parse_args()
    if args.cmd == "doctor":
        raise SystemExit(_cmd_doctor())
    if args.cmd == "bench-fps":
        raise SystemExit(_cmd_bench_fps(args.seconds, args.target_fps, not args.no_ocr, not args.no_uia))
    if args.cmd == "bench-agy":
        raise SystemExit(asyncio.run(_cmd_bench_agy(args.model, args.turns)))
    if args.cmd == "run":
        raise SystemExit(asyncio.run(_cmd_run(args.goal, not args.live, args.max_turns, args.no_planner)))
    if args.cmd == "mcp":
        from open_skydive.mcp_server import run_mcp_server

        run_mcp_server(dry_run=not args.live)
    if args.cmd == "app":
        from open_skydive.ui.overlay import launch_overlay

        launch_overlay(live=args.live, no_warmup=args.no_warmup)
