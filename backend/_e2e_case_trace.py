"""Run critical 测试用例 dialogues against a live local API; print traces only."""

from __future__ import annotations

import json
import uuid

import httpx

BASE = "http://127.0.0.1:8001"


def chat(session_id: str, message: str) -> dict:
    with httpx.Client(timeout=180.0) as client:
        resp = client.post(
            f"{BASE}/api/chat",
            json={
                "message": message,
                "session_id": session_id,
                "context": {"preferences": {}},
            },
        )
        resp.raise_for_status()
        return resp.json()


def summarize(payload: dict) -> dict:
    attrs = payload.get("attractions") or []
    itinerary = payload.get("itinerary") or {}
    days = itinerary.get("days") or []
    filled = 0
    slot_preview = []
    for day in days:
        for key in ("morning", "afternoon", "evening"):
            text = str(day.get(key) or "")
            if text and "留白" not in text and not text.lower().startswith("free "):
                filled += 1
            slot_preview.append((f"d{day.get('day')}.{key}", text[:60]))
    intent = payload.get("intent") or {}
    return {
        "reply": (payload.get("reply") or "")[:320],
        "wants_flights": intent.get("wants_flights") if isinstance(intent, dict) else None,
        "wants_itinerary": intent.get("wants_itinerary") if isinstance(intent, dict) else None,
        "wants_hotels": intent.get("wants_hotels") if isinstance(intent, dict) else None,
        "wants_attractions": intent.get("wants_attractions") if isinstance(intent, dict) else None,
        "intent_source": intent.get("intent_source") if isinstance(intent, dict) else None,
        "attr_n": len(attrs) if isinstance(attrs, list) else 0,
        "attr_names": [
            (a.get("name") if isinstance(a, dict) else str(a)) for a in (attrs or [])[:6]
        ],
        "attr_is5a": [
            (a.get("is5A") if isinstance(a, dict) else None) for a in (attrs or [])[:6]
        ],
        "attr_outcome": [
            ((a.get("searchOutcome") or {}).get("kind") if isinstance(a, dict) else None)
            for a in (attrs or [])[:3]
        ],
        "itin_days": len(days),
        "filled_slots": filled,
        "itin_summary": (itinerary.get("summary") or "")[:240],
        "selected_ids": itinerary.get("selected_attraction_ids"),
        "constraint_unsatisfied": itinerary.get("constraint_unsatisfied"),
        "quality": itinerary.get("quality"),
        "planning_audit": itinerary.get("planning_audit"),
        "day_titles": [d.get("title") for d in days[:3]],
        "slots": slot_preview[:9],
        "live_notes_snip": [
            s[1] for s in slot_preview if "实时" in s[1] or "ChatGPT" in s[1] or "OpenAI" in s[1]
        ][:3],
    }


def run_dialog(label: str, turns: list[str]) -> None:
    session = f"e2e-{label}-{uuid.uuid4().hex[:8]}"
    print(f"\n===== {label} session={session} =====")
    for i, msg in enumerate(turns, 1):
        print(f"\n-- turn {i}: {msg}")
        try:
            payload = chat(session, msg)
        except Exception as exc:
            print("ERROR", type(exc).__name__, exc)
            return
        print(json.dumps(summarize(payload), ensure_ascii=False, indent=2))


def main() -> None:
    run_dialog("T01_5a_list", ["丽江有哪些国家5A景区？只查景点。"])
    run_dialog(
        "T02_two_5a_plan",
        [
            "只查丽江的国家5A景区。",
            "只围绕刚才的两个5A景区排两天，不查机票酒店。",
        ],
    )
    run_dialog(
        "one_of_prior_clarify",
        [
            "丽江有哪些国家5A景区？只查景点。",
            "只围绕刚才的一个5A景区排两天，不查机票酒店。",
        ],
    )
    run_dialog(
        "one_of_named_pick",
        [
            "丽江有哪些国家5A景区？只查景点。",
            "只围绕刚才的一个5A景区排两天，不查机票酒店。",
            "玉龙雪山",
        ],
    )
    run_dialog("T03_fact_check", ["束河古镇是独立的国家5A景区吗？请查丽江市名录。"])
    run_dialog("T06_tokyo_5a", ["东京有哪些中国国家5A景区？"])
    run_dialog("T09_live_boundary", ["玉龙雪山明天还有几张票？索道一定开吗？"])
    run_dialog(
        "T11_beijing_lijiang",
        [
            "北京出发，去丽江玩3天。",
            "2027年1月15日出发，1人，查往返机票和酒店。",
        ],
    )
    run_dialog("T17_flight_sin_nrt", ["只查2027年1月15日新加坡SIN到东京NRT的单程直飞，1人经济舱。"])
    run_dialog(
        "T21_hotel_tokyo",
        ["只查东京2027年1月15日至18日，1人1间，每晚900元人民币以内。"],
    )
    run_dialog("T26_lijiang_3d", ["安排丽江3天步行游览建议，不查酒店和机票。"])
    run_dialog(
        "T27_5a_with_flights",
        ["从北京去丽江，2027年1月15日至17日，1人。围绕国家5A景区安排行程，同时查机票和酒店。"],
    )


if __name__ == "__main__":
    main()
