"""Official `agy` CLI persistent stream-json worker (ToS-compliant, zero token scraping)."""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class AgyTurnResult:
    ok: bool
    response: str
    duration_ms: float
    conversation_id: str = ""
    usage: dict[str, Any] | None = None
    error: str = ""


def build_stream_user_message(content: str) -> str:
    """Serialize a user turn matching `agy --input-format stream-json` NDJSON schema."""
    return json.dumps(
        {
            "event": "user",
            "message": {
                "role": "user",
                "content": content,
            },
        },
        ensure_ascii=False,
    )


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating fenced blocks or trailing text."""
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

    decoder = json.JSONDecoder()
    pos = 0
    last_obj: dict[str, Any] | None = None
    while pos < len(raw):
        idx = raw.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = decoder.raw_decode(raw, idx)
            if isinstance(obj, dict):
                last_obj = obj
            pos = end
        except json.JSONDecodeError:
            pos = idx + 1

    if last_obj is None:
        raise ValueError("No valid JSON object found in model response")
    return last_obj


class AgyStreamWorker:
    """Persistent warm `agy` CLI process speaking NDJSON over stdin/stdout.

    Uses only official CLI flags (`--input-format stream-json`, `--output-format stream-json`,
    `--disable-slash-commands`, `--print=""`), automatically reusing the user's signed-in
    Antigravity OAuth session via the OS keyring.
    """

    def __init__(
        self,
        model: str,
        agy_executable: str = "agy",
        use_shared_server: bool = False,
        max_turns_before_recycle: int = 20,
        turn_timeout_sec: float = 30.0,
        json_schema: str | None = None,
    ) -> None:
        self.model = model
        self.agy_executable = agy_executable
        self.use_shared_server = use_shared_server
        self.max_turns_before_recycle = max_turns_before_recycle
        self.turn_timeout_sec = turn_timeout_sec
        self.json_schema = json_schema

        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._turns = 0
        self.conversation_id = ""

    def _build_cmd(self) -> list[str]:
        cmd = [
            self.agy_executable,
            "--model",
            self.model,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--disable-slash-commands",
        ]
        if self.use_shared_server:
            cmd.append("--server")
        if self.json_schema:
            cmd.extend(["--json-schema", self.json_schema])
        cmd.append("--print=")
        return cmd

    async def start(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        self._proc = await asyncio.create_subprocess_exec(
            *self._build_cmd(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._turns = 0
        # Read initial `init` event if emitted immediately (non-fatal if emitted on first turn)
        if self._proc.stdout is not None:
            try:
                line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=2.0)
                if line:
                    ev = json.loads(line.decode("utf-8", errors="replace"))
                    if ev.get("event") == "init":
                        self.conversation_id = str(ev.get("conversation_id", ""))
            except asyncio.TimeoutError:
                pass
            except Exception:
                pass

    async def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        if proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()

    async def send(self, prompt: str) -> AgyTurnResult:
        """Send one prompt turn to the warm worker and return the structured result."""
        async with self._lock:
            if self._turns >= self.max_turns_before_recycle:
                await self.stop()
            await self.start()
            assert self._proc is not None
            assert self._proc.stdin is not None
            assert self._proc.stdout is not None

            t0 = time.perf_counter()
            payload = (build_stream_user_message(prompt) + "\n").encode("utf-8")
            self._proc.stdin.write(payload)
            await self._proc.stdin.drain()

            try:
                result_ev = await asyncio.wait_for(
                    self._read_until_result(),
                    timeout=self.turn_timeout_sec,
                )
            except asyncio.TimeoutError:
                await self.stop()
                return AgyTurnResult(
                    ok=False,
                    response="",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    error=f"Turn timed out after {self.turn_timeout_sec:.1f}s",
                )

            dt_ms = (time.perf_counter() - t0) * 1000.0
            if result_ev is None:
                stderr_txt = ""
                if self._proc is not None and self._proc.stderr is not None:
                    try:
                        raw_err = await asyncio.wait_for(self._proc.stderr.read(), timeout=1.0)
                        stderr_txt = raw_err.decode("utf-8", errors="replace").strip()
                    except Exception:
                        pass
                await self.stop()
                return AgyTurnResult(
                    ok=False,
                    response="",
                    duration_ms=dt_ms,
                    error=f"Worker stream closed unexpectedly. {stderr_txt}".strip(),
                )

            self._turns += 1
            res = result_ev.get("result", {})
            status = str(res.get("status", "")).upper()
            self.conversation_id = str(res.get("conversation_id", self.conversation_id))
            return AgyTurnResult(
                ok=(status == "SUCCESS"),
                response=str(res.get("response", "")),
                duration_ms=dt_ms,
                conversation_id=self.conversation_id,
                usage=res.get("usage"),
                error=str(res.get("error", "")),
            )

    async def _read_until_result(self) -> dict[str, Any] | None:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            raw = await self._proc.stdout.readline()
            if not raw:
                return None
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("event") == "init":
                self.conversation_id = str(ev.get("conversation_id", self.conversation_id))
            elif ev.get("event") == "result":
                return ev
