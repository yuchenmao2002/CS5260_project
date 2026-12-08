"""V4 stage helpers: slim prompts/schemas and tighter history (no extra LLM)."""

from __future__ import annotations

import json
import os
from typing import Any


def stage_level() -> int:
    # Read env each call so ablation subprocesses pick up SMARTFLIGHT_V4_STAGE.
    # SELECTED = E1: prompt/schema slim only. E2/E3 token wins hurt multiturn TCR.
    stage = (os.getenv("SMARTFLIGHT_V4_STAGE") or "SELECTED").strip().upper() or "SELECTED"
    return {"E0": 0, "E1": 1, "E2": 2, "E3": 3, "SELECTED": 1}.get(stage, 1)


def x_flag(name: str) -> bool:
    """Competitive opts: SMARTFLIGHT_X1/X2/X3.

    Explicit env wins. Otherwise SELECTED/E1+ defaults enable X1+X3 (ablation winners);
    X2 stays off (negligible token gain, keep display history intact).
    """
    raw = os.getenv(f"SMARTFLIGHT_{name.upper()}")
    if raw is not None and str(raw).strip() != "":
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}
    key = name.lower()
    if stage_level() >= 1 and key in {"x1", "x3"}:
        return True
    return False


_SYSTEM_E0 = None  # placeholder; agent keeps original as default string

SYSTEM_E1 = """You are SmartFlight: itineraries, flights, hotels, attractions.
Use time_context as the clock. Prefer *_when + duration_days/nights; server resolves dates.
Canonical trip: start_date + duration_days (inclusive). Do not invent prices or origins.
Call a tool only if the latest user message asks for that task or clearly resumes it.
Emit all needed tools in one response when the user asks for several.
Missing required args → ask briefly, no tool. Unavailable tool → say so, do not retry.
update_trip only for the real trip; save_preference only for lasting prefs; else record_trip when facts change without search.
Never store passwords/IDs or claim payment. Unsupported booking/change/refund: say so and offer search/plan only.
"""

SYSTEM_E3 = SYSTEM_E1 + (
    "Honor the latest date/preference edits; do not reuse superseded values.\n"
    "Pure chitchat/thanks: no business tools. Resume messages may refresh only what they ask.\n"
    "Do not re-run unrelated tools from earlier turns.\n"
)


def system_prompt(original: str) -> str:
    level = stage_level()
    if level <= 0:
        return original
    if level >= 3:
        return SYSTEM_E3
    return SYSTEM_E1


def slim_context_block(
    *,
    time_context: dict,
    context: dict,
    preferences: dict,
    overrides: dict,
    known: list[str],
) -> str:
    level = stage_level()
    if level < 2:
        return (
            "time_context="
            + json.dumps(time_context, ensure_ascii=False, default=str)
            + "\ntrip_context="
            + json.dumps(context, ensure_ascii=False, default=str)
            + "\nuser_preferences="
            + json.dumps(preferences, ensure_ascii=False, default=str)
            + "\npreference_overrides="
            + json.dumps(overrides, ensure_ascii=False, default=str)
            + "\nPreference layers: tool args > preference_overrides > user_preferences. "
            "home_city is durable home; origin is this trip. "
            "Temporary star/budget/stop changes belong in tool args/overrides. "
            "save_preference only for lasting prefs."
            + "\nstored_result_kinds="
            + json.dumps(known, ensure_ascii=False)
            + "\nweekday_index: 0=Monday .. 6=Sunday"
        )

    # E2+: drop empty keys and long prose.
    def _trim(d: dict) -> dict:
        out = {}
        for k, v in (d or {}).items():
            if v in (None, "", [], {}):
                continue
            if k in {"end_date", "return_date", "check_out", "days"} and "start_date" in (d or {}):
                # Prefer canonical start+duration; keep if no duration.
                if (d or {}).get("duration_days") not in (None, ""):
                    continue
            out[k] = v
        return out

    tc = {
        k: time_context.get(k)
        for k in ("current_date", "current_weekday", "timezone", "current_weekday_index")
        if time_context.get(k) not in (None, "")
    }
    return (
        "time_context="
        + json.dumps(tc, ensure_ascii=False, default=str)
        + "\ntrip_context="
        + json.dumps(_trim(context), ensure_ascii=False, default=str)
        + "\nuser_preferences="
        + json.dumps(_trim(preferences), ensure_ascii=False, default=str)
        + "\npreference_overrides="
        + json.dumps(_trim(overrides), ensure_ascii=False, default=str)
        + "\nlayers: args>overrides>preferences; stored="
        + json.dumps(known, ensure_ascii=False)
    )


def compact_completed_tool_batches(
    messages: list[dict],
    *,
    keep_recent_batches: int = 2,
    force: bool = False,
) -> list[dict]:
    """E2+ (or X1 force): collapse older completed tool batches to short assistant notes.

    keep_recent_batches defaults to 2 after ablation showed keep=1 hurt multiturn TCR.
    SELECTED stays at E1 so this path is off by default unless force=True (final-reply X1).
    """
    if not messages:
        return messages
    if not force and stage_level() < 2:
        return messages

    # Find assistant indices that have tool_calls
    batches: list[tuple[int, int]] = []  # (assistant_idx, end_idx inclusive)
    i = 0
    while i < len(messages):
        msg = messages[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            ids = {
                str(c.get("id"))
                for c in msg["tool_calls"]
                if isinstance(c, dict) and c.get("id")
            }
            j = i + 1
            seen = set()
            while j < len(messages) and messages[j].get("role") == "tool":
                seen.add(str(messages[j].get("tool_call_id") or ""))
                j += 1
            if ids and ids.issubset(seen):
                batches.append((i, j - 1))
                i = j
                continue
        i += 1

    if len(batches) <= keep_recent_batches:
        return messages

    drop_ranges = batches[:-keep_recent_batches]
    drop_idx = set()
    replacements: dict[int, dict] = {}
    for start, end in drop_ranges:
        tool_bits = []
        for k in range(start + 1, end + 1):
            content = messages[k].get("content") or ""
            try:
                body = json.loads(content)
                tool_bits.append(
                    {
                        "tool": body.get("tool") or messages[k].get("name"),
                        "status": body.get("status"),
                        "flights_count": body.get("flights_count"),
                        "hotels_count": body.get("hotels_count"),
                        "itinerary_days": body.get("itinerary_days"),
                    }
                )
            except json.JSONDecodeError:
                tool_bits.append({"raw": content[:120]})
        text = (messages[start].get("content") or "").strip()
        note = text or "Tool results summarized."
        replacements[start] = {
            "role": "assistant",
            "content": note + "\n" + json.dumps({"prior_tools": tool_bits}, ensure_ascii=False)[:500],
        }
        for k in range(start, end + 1):
            drop_idx.add(k)

    out = []
    for idx, msg in enumerate(messages):
        if idx in replacements:
            out.append(replacements[idx])
            continue
        if idx in drop_idx:
            continue
        out.append(msg)
    return out


def slim_temporal_properties(props: dict[str, Any]) -> dict[str, Any]:
    """Shorter temporal field descriptions (E1+)."""
    if stage_level() < 1:
        return props
    short = {
        "absolute_date": {"type": "string", "description": "YYYY-MM-DD"},
        "relative_days": {"type": "integer", "description": "0=today,1=tomorrow"},
        "weekday": {"type": "integer", "description": "0=Mon..6=Sun"},
        "week_offset": {"type": "integer", "description": "0=this week,1=next"},
        "month_offset": {"type": "integer"},
        "day_of_month": {"type": "integer"},
        "year": {"type": "integer"},
        "month": {"type": "integer"},
        "relative_to_existing_date": props.get("relative_to_existing_date")
        or {"type": "string"},
        "shift_days": {"type": "integer"},
        "expected_weekday": {"type": "integer"},
    }
    # preserve enum if present
    if isinstance(props.get("relative_to_existing_date"), dict) and props["relative_to_existing_date"].get("enum"):
        short["relative_to_existing_date"] = {
            "type": "string",
            "enum": props["relative_to_existing_date"]["enum"],
        }
    return short
