"""Tests for official `agy` stream-json protocol formatting and JSON extraction."""

from __future__ import annotations

import json
import time

import pytest

from open_skydive.workers.agy_client import build_stream_user_message, extract_json_object
from open_skydive.workers.fast_pool import TokenBucketRateLimiter


def test_build_stream_user_message_matches_agy_schema():
    raw = build_stream_user_message("Hello world")
    obj = json.loads(raw)
    assert obj == {
        "event": "user",
        "message": {"role": "user", "content": "Hello world"},
    }


def test_extract_json_object_handles_fenced_markdown():
    text = '```json\n{"summary": "ok", "actions": [], "goal_completed": true}\n```'
    data = extract_json_object(text)
    assert data["summary"] == "ok"
    assert data["goal_completed"] is True


def test_extract_json_object_handles_multiple_objects_and_extra_data():
    text = (
        '{"summary": "first", "actions": []}\n'
        '{"summary": "final", "actions": [], "goal_completed": true}\n'
        "Trailing note"
    )
    data = extract_json_object(text)
    assert data["summary"] == "final"
    assert data["goal_completed"] is True


@pytest.mark.asyncio
async def test_rate_limiter_enforces_min_interval():
    limiter = TokenBucketRateLimiter(min_interval_sec=0.08, max_per_minute=60)
    t0 = time.monotonic()
    await limiter.acquire()
    await limiter.acquire()
    elapsed = time.monotonic() - t0
    assert elapsed >= 0.07
