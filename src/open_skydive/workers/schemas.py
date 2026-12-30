"""JSON Schemas passed to `agy --json-schema` for strict structured output."""

from __future__ import annotations

import json

from open_skydive.models import PlanSpec, TacticalDecision


def tactical_decision_schema_str() -> str:
    return json.dumps(TacticalDecision.model_json_schema(), separators=(",", ":"))


def plan_spec_schema_str() -> str:
    return json.dumps(PlanSpec.model_json_schema(), separators=(",", ":"))
