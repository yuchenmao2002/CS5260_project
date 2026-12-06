"""Multi-turn TurnDecision sticky-pollution + regression traces (in-process graph)."""

from __future__ import annotations

import json
import uuid

from smartflight.agent.agent import graph
from smartflight.services import nlu as nlu_service
from smartflight.services.turn_decision import HISTORY_LIMIT


def _approx_reply(result: dict) -> str:
    """Mirror chat reply selection for non-flight turns (sticky audit)."""
    tc = result.get("trip_clarification") or {}
    if tc.get("action") == "discuss" and tc.get("question"):
        return str(tc.get("question"))
    err = (result.get("error_message") or "").strip()
    if err:
        return err
    parts: list[str] = []
    attrs = result.get("attraction_choices") or []
    itin = result.get("itinerary_plan") or {}
    hotels = result.get("hotel_choices") or []
    flights = result.get("flight_choices") or []
    if attrs:
        names = ", ".join((a.get("name") or "?") for a in attrs[:4])
        parts.append(f"景点/5A: {names}（共{len(attrs)}）")
    if itin:
        parts.append((itin.get("summary") or "已生成行程")[:180])
    if hotels:
        parts.append(f"酒店选项 {len(hotels)} 个")
    if flights:
        parts.append(f"航班选项 {len(flights)} 个")
    return "\n".join(parts) if parts else "(empty reply)"


def _persist_assistant(session_id: str, result: dict, reply: str) -> None:
    snapshot = graph.get_state({"configurable": {"thread_id": session_id}})
    values = getattr(snapshot, "values", None) or {}
    history = list(values.get("history") or result.get("history") or [])
    if not history:
        return
    last = dict(history[-1])
    last["assistant_reply"] = (reply or "")[:2000]
    cards = []
    for index, item in enumerate(result.get("attraction_choices") or [], 1):
        if not isinstance(item, dict):
            continue
        cards.append(
            {
                "display_index": index,
                "entityId": item.get("entityId") or item.get("id"),
                "name": item.get("name"),
                "is5A": item.get("is5A"),
            }
        )
    last["attraction_summary"] = cards[:12]
    itin = result.get("itinerary_plan") or {}
    if itin.get("selected_attraction_ids"):
        last["selected_attraction_ids"] = list(itin.get("selected_attraction_ids") or [])
    if result.get("turn_decision"):
        last["turn_decision"] = result.get("turn_decision")
    if result.get("trip_clarification"):
        last["trip_clarification"] = result.get("trip_clarification")
    history[-1] = last
    graph.update_state(
        {"configurable": {"thread_id": session_id}},
        {"history": history[-HISTORY_LIMIT:]},
    )


def summarize(result: dict, reply: str) -> dict:
    brief = result.get("trip_brief") or {}
    decision = result.get("turn_decision") or {}
    attrs = result.get("attraction_choices") or []
    itinerary = result.get("itinerary_plan") or {}
    days = itinerary.get("days") or []
    return {
        "reply": (reply or "")[:220],
        "error_message": (result.get("error_message") or "")[:220] or None,
        "turn_decision": {
            "act": decision.get("act"),
            "task_relation": decision.get("task_relation"),
            "business_ops": decision.get("business_ops"),
            "pending_action": decision.get("pending_action"),
            "clear_scenic_query": (decision.get("constraints") or {}).get("clear_scenic_query"),
            "scenic_query_constraint": (decision.get("constraints") or {}).get("scenic_query"),
            "destination_constraint": (decision.get("constraints") or {}).get("destination"),
            "days_constraint": (decision.get("constraints") or {}).get("days"),
            "notes": (decision.get("notes") or "")[:160] or None,
        },
        "brief": {
            "destination": brief.get("destination"),
            "departure_city": brief.get("departure_city"),
            "days": brief.get("days"),
            "scenic_query": brief.get("scenic_query"),
            "scenic_5a_only": brief.get("scenic_5a_only"),
            "last_task_op": brief.get("last_task_op"),
            "discussion_phase": brief.get("discussion_phase"),
        },
        "travel_intent": result.get("travel_intent"),
        "trip_clarification": {
            "action": (result.get("trip_clarification") or {}).get("action"),
            "phase": (result.get("trip_clarification") or {}).get("phase"),
            "question": ((result.get("trip_clarification") or {}).get("question") or "")[:160],
        },
        "attr_n": len(attrs) if isinstance(attrs, list) else 0,
        "attr_names": [
            (a.get("name") if isinstance(a, dict) else str(a)) for a in (attrs or [])[:6]
        ],
        "attr_outcomes": [
            ((a.get("searchOutcome") or {}).get("kind") if isinstance(a, dict) else None)
            for a in (attrs or [])[:3]
        ],
        "itin_days": len(days),
        "itin_summary": (itinerary.get("summary") or "")[:180],
        "flights_n": len(result.get("flight_choices") or []),
        "hotels_n": len(result.get("hotel_choices") or []),
    }


def run_dialog(label: str, turns: list[str]) -> None:
    session = f"mt-{label}-{uuid.uuid4().hex[:8]}"
    print(f"\n===== {label} session={session} =====")
    for i, msg in enumerate(turns, 1):
        print(f"\n-- turn {i}: {msg}")
        try:
            result = nlu_service.run_flight_search(msg, session_id=session)
            reply = _approx_reply(result)
            _persist_assistant(session, result, reply)
        except Exception as exc:
            print("ERROR", type(exc).__name__, exc)
            return
        print(json.dumps(summarize(result, reply), ensure_ascii=False, indent=2))


def main() -> None:
    run_dialog(
        "sticky_shuhe_to_new_trip",
        [
            "丽江有哪些国家5A景区？只查景点。",
            "只围绕刚才的一个5A景区排两天，不查机票酒店。",
            "丽江古城",
            "束河古镇是独立的国家5A景区吗？",
            "北京出发，去丽江玩3天。",
        ],
    )
    run_dialog(
        "sticky_factcheck_to_guilin",
        [
            "束河古镇是独立的国家5A景区吗？请查丽江市名录。",
            "我想从上海去桂林玩4天，先规划行程，暂不查机票。",
        ],
    )
    run_dialog("T17_flight_sin_nrt", ["只查2027年1月15日新加坡SIN到东京NRT的单程直飞，1人经济舱。"])
    run_dialog(
        "T21_hotel_tokyo",
        ["只查东京2027年1月15日至18日，1人1间，每晚900元人民币以内。"],
    )
    run_dialog("T01_5a_list", ["丽江有哪些国家5A景区？只查景点。"])
    run_dialog("T03_fact_check", ["束河古镇是独立的国家5A景区吗？请查丽江市名录。"])
    run_dialog("T06_tokyo_5a", ["东京有哪些中国国家5A景区？"])


if __name__ == "__main__":
    main()
