"""Unified context-aware turn decision: one LLM authority + deterministic apply.

History is context for understanding, not an automatic execution inheritance.
Downstream nodes must not re-decide overall intent via keywords or sticky OR.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from smartflight.config import settings
from smartflight.services.intent_validate import (
    PRODUCT_KEYS,
    merge_product_ops,
    validate_travel_intent,
)
from smartflight.services.llm import chat_model, get_llm_client

logger = logging.getLogger(__name__)

HISTORY_LIMIT = 20

ATTRACTION_BUSINESS_OPS = frozenset(
    {
        "attractions_search",
        "rating_fact_check",
        "attraction_intro",
        "compare",
        "select_attractions",
    }
)
ITINERARY_BUSINESS_OPS = frozenset({"plan_itinerary"})
QUOTE_BUSINESS_OPS = frozenset({"flight_search", "hotel_search"})

Act = Literal["execute", "clarify", "answer_direct", "refuse", "chitchat"]
TaskRelation = Literal[
    "new_task",
    "continue_task",
    "modify_task",
    "answer_clarification",
    "refresh",
    "discuss_results",
    "cancel_task",
]
BusinessOp = Literal[
    "attractions_search",
    "rating_fact_check",
    "attraction_intro",
    "compare",
    "select_attractions",
    "plan_itinerary",
    "flight_search",
    "hotel_search",
    "none",
]
ProductOp = Literal["keep", "enable", "disable", "add", "remove", "replace"]
PendingAction = Literal["keep", "resolve", "cancel", "supersede"]
Language = Literal["zh", "en"]


class ConstraintPatch(BaseModel):
    """Slot updates for this turn. Null = unchanged; explicit clear uses clear_* flags."""

    destination: Optional[str] = None
    departure_city: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    days: Optional[int] = None
    nights: Optional[int] = None
    travelers: Optional[int] = None
    scenic_query: Optional[str] = None
    scenic_region: Optional[str] = None
    scenic_5a_only: Optional[bool] = None
    scenic_national: Optional[bool] = None
    clear_scenic_query: bool = Field(
        default=False,
        description="True when prior scenic_query must not carry into this turn.",
    )
    clear_destination: bool = False
    interests: Optional[list[str]] = None
    pace: Optional[str] = None
    hotel_budget_per_night: Optional[float] = None
    hotel_budget_currency: Optional[str] = None
    hotel_area: Optional[str] = None


class TurnDecision(BaseModel):
    """Authoritative per-turn semantic decision."""

    in_scope: bool = Field(
        description="False for chitchat/coding/math/unrelated topics outside travel help."
    )
    act: Act = Field(
        description="execute | clarify | answer_direct | refuse | chitchat"
    )
    task_relation: TaskRelation = Field(
        description=(
            "new_task | continue_task | modify_task | answer_clarification | "
            "refresh | discuss_results | cancel_task"
        )
    )
    ref_task_id: Optional[str] = None
    ref_result_set_ids: list[str] = Field(default_factory=list)
    business_ops: list[BusinessOp] = Field(
        default_factory=list,
        description="Zero or more business operations for this turn.",
    )
    flights_op: ProductOp = "keep"
    hotels_op: ProductOp = "keep"
    itinerary_op: ProductOp = "keep"
    attractions_op: ProductOp = "keep"
    constraints: ConstraintPatch = Field(default_factory=ConstraintPatch)
    pending_action: PendingAction = "keep"
    ambiguities: list[str] = Field(default_factory=list)
    clarify_question: Optional[str] = None
    language: Language = "zh"
    assistant_context_used: bool = False
    notes: Optional[str] = Field(
        default=None,
        description="Short rationale for audit; never invent tool results here.",
    )


def compact_result_sets(result_sets: list[dict] | None, *, limit_sets: int = 3) -> list[dict]:
    rows: list[dict] = []
    for rs in list(result_sets or [])[-limit_sets:]:
        items = []
        for item in rs.get("items") or []:
            snap = item.get("snapshot") or {}
            items.append(
                {
                    "display_index": item.get("display_index"),
                    "entity_id": item.get("entity_id"),
                    "name": snap.get("name"),
                    "is5A": snap.get("is5A"),
                    "region": snap.get("region"),
                }
            )
        rows.append(
            {
                "result_set_id": rs.get("result_set_id"),
                "destination": rs.get("destination"),
                "query_summary": rs.get("query_summary"),
                "items": items,
            }
        )
    return rows


def build_conversation_context(state: dict, *, limit: int = HISTORY_LIMIT) -> str:
    """Full dialogue context for understand_turn (user + assistant + compact tools)."""
    parts: list[str] = []
    history = list(state.get("history") or [])[-limit:]
    for index, turn in enumerate(history, 1):
        user = turn.get("user_input") or ""
        assistant = turn.get("assistant_reply") or ""
        clarify = ""
        tc = turn.get("trip_clarification") or {}
        if isinstance(tc, dict) and tc.get("question"):
            clarify = str(tc.get("question"))
        fc = turn.get("clarification") or {}
        if isinstance(fc, dict) and fc.get("question"):
            clarify = clarify or str(fc.get("question"))
        cards = turn.get("attraction_summary") or []
        selected = turn.get("selected_attraction_ids") or []
        parts.append(f"### Turn {index}")
        parts.append(f"User: {user}")
        if assistant:
            parts.append(f"Assistant: {assistant[:800]}")
        if clarify and clarify not in (assistant or ""):
            parts.append(f"AssistantClarification: {clarify[:400]}")
        if cards:
            parts.append(f"ShownAttractions: {json.dumps(cards, ensure_ascii=False)[:600]}")
        if selected:
            parts.append(f"SelectedIds: {selected}")

    brief = state.get("trip_brief") or {}
    intent = state.get("travel_intent") or {}
    pending = state.get("pending_clarification") or brief.get("pending_clarification")
    selection = state.get("attraction_selection") or {}
    parts.append("### CurrentState")
    parts.append(
        "travel_intent="
        + json.dumps(
            {k: intent.get(k) for k in PRODUCT_KEYS},
            ensure_ascii=False,
        )
    )
    parts.append(
        "trip_brief="
        + json.dumps(
            {
                "destination": brief.get("destination"),
                "destination_label": brief.get("destination_label"),
                "departure_city": brief.get("departure_city"),
                "days": brief.get("days"),
                "start_date": brief.get("start_date"),
                "end_date": brief.get("end_date"),
                "scenic_query": brief.get("scenic_query"),
                "scenic_5a_only": brief.get("scenic_5a_only"),
                "scenic_national": brief.get("scenic_national"),
                "language": brief.get("language"),
                "discussion_phase": brief.get("discussion_phase"),
                "confirmed": brief.get("confirmed"),
                "last_task_op": brief.get("last_task_op"),
            },
            ensure_ascii=False,
        )
    )
    if pending:
        parts.append(
            "pending="
            + json.dumps(
                {
                    "kind": pending.get("kind"),
                    "status": pending.get("status"),
                    "question": pending.get("question"),
                    "task_id": pending.get("task_id"),
                    "reference_context": pending.get("reference_context"),
                },
                ensure_ascii=False,
            )[:800]
        )
    parts.append(
        "selection="
        + json.dumps(
            {
                "selected_ids": selection.get("selected_ids"),
                "candidate_ids": (selection.get("candidate_ids") or [])[:12],
                "total_count_constraint": selection.get("total_count_constraint"),
                "policy": selection.get("policy"),
            },
            ensure_ascii=False,
        )
    )
    parts.append(
        "result_sets="
        + json.dumps(compact_result_sets(state.get("attraction_result_sets")), ensure_ascii=False)[
            :2500
        ]
    )
    return "\n".join(parts)


def understand_turn_llm(state: dict) -> TurnDecision | None:
    if not settings.llm_enabled:
        return None
    user_input = (state.get("user_input") or "").strip()
    if not user_input:
        return TurnDecision(
            in_scope=True,
            act="clarify",
            task_relation="continue_task",
            business_ops=[],
            clarify_question="请再说一次您的旅行需求。",
            language="zh",
        )
    context = build_conversation_context(state)
    system = (
        "You are the UNIFIED turn-understanding module for SmartFlight "
        "(flights, hotels, day-by-day itineraries, attractions / China national 5A).\n"
        "Produce ONE TurnDecision for the LATEST user message using the full conversation context.\n"
        "History is evidence for understanding — NOT automatic instructions to re-run old tools.\n\n"
        "Rules:\n"
        "- Decide task_relation: new_task when the user starts a disjoint goal "
        "(e.g. after a fact-check they ask to plan a new trip from Beijing to Lijiang).\n"
        "- continue_task / modify_task only when clearly working on the same task.\n"
        "- answer_clarification when answering an open clarifying question "
        "(name, ordinal, yes/no to that question). If pending asked which attraction to plan around "
        "and the user names one, use select_attractions (and plan_itinerary if they already asked to plan) "
        "— do NOT treat that name as rating_fact_check.\n"
        "- fact verification ('is X an independent 5A?') → business_ops=[rating_fact_check], "
        "NOT select_attractions; set scenic_query in constraints; when replacing a prior scenic_query "
        "set clear_scenic_query=true AND set the new scenic_query in the same constraints.\n"
        "- Mentioning a place name is NOT automatically select_attractions "
        "(unless it answers an open selection/clarification question).\n"
        "- When starting plan_itinerary / flight_search as a new_task after a prior fact_check, "
        "set clear_scenic_query=true unless the user still asks about that same spot.\n"
        "- new_task MUST NOT inherit prior attraction selection / total_count_constraint; "
        "leave ref_result_set_ids empty unless the user clearly refers to prior cards.\n"
        "- City-wide 5A / attractions list: set destination (+ scenic_5a_only), "
        "do NOT copy the city name into scenic_query (that triggers exact name match).\n"
        "- product ops are relative to previous intent: enable/disable/keep/replace.\n"
        "- For new_task with a clear product focus, prefer replace or explicit enable/disable "
        "so old products do not stick.\n"
        "- act=clarify when important ambiguity remains; do NOT execute the previous task by default.\n"
        "- act=chitchat/refuse for greetings or out-of-scope; no tools.\n"
        "- language=zh when the latest user message is Chinese-dominant.\n"
        "- Never invent entity IDs, flights, hotels, prices, or coordinates.\n"
        "- Allow multiple business_ops in one turn when the user asks for several products.\n"
        "- refresh of flights and/or hotels: business_ops MUST be only flight_search and/or "
        "hotel_search — NEVER include plan_itinerary / attractions_search unless the user "
        "explicitly asks to rebuild or adjust the itinerary this turn.\n"
        "- Adding dates/travelers alone is constraint update, NOT plan_itinerary.\n"
        "- Asking to re-check prices / 再查一次机票酒店 is refresh of quote ops only.\n"
    )
    try:
        client = get_llm_client()
        response = client.beta.chat.completions.parse(
            model=chat_model(),
            messages=[
                {"role": "system", "content": system},
                {"role": "system", "content": f"Conversation context:\n{context}"},
                {"role": "user", "content": user_input},
            ],
            response_format=TurnDecision,
        )
        parsed = response.choices[0].message.parsed
        if parsed is None:
            return None
        return parsed
    except Exception:
        logger.warning("understand_turn LLM failed", exc_info=True)
        return None


def fallback_turn_decision(state: dict) -> TurnDecision:
    """Minimal safe default when LLM unavailable — do not re-execute prior task."""
    text = state.get("user_input") or ""
    chinese = bool(any("\u4e00" <= ch <= "\u9fff" for ch in text))
    pending = state.get("pending_clarification") or (state.get("trip_brief") or {}).get(
        "pending_clarification"
    )
    if pending and pending.get("status") == "open" and len(text.strip()) <= 40:
        return TurnDecision(
            in_scope=True,
            act="execute",
            task_relation="answer_clarification",
            business_ops=["select_attractions"],
            pending_action="resolve",
            language="zh" if chinese else "en",
            notes="fallback_pending_short_answer",
        )
    return TurnDecision(
        in_scope=True,
        act="clarify",
        task_relation="continue_task",
        business_ops=[],
        pending_action="keep",
        clarify_question=(
            "我暂时无法可靠理解本轮意图。请说明要查机票、酒店、景点/5A，还是安排行程？"
            if chinese
            else "I could not reliably understand this turn. Ask about flights, hotels, attractions, or an itinerary."
        ),
        language="zh" if chinese else "en",
        notes="fallback_llm_unavailable",
    )


def decision_to_product_ops(decision: TurnDecision) -> dict[str, str]:
    return {
        "flights_op": decision.flights_op,
        "hotels_op": decision.hotels_op,
        "itinerary_op": decision.itinerary_op,
        "attractions_op": decision.attractions_op,
    }


def derive_product_ops_from_business(decision: TurnDecision) -> dict[str, str]:
    """If model left all keep but listed business ops, derive enables/disables."""
    ops = decision_to_product_ops(decision)
    business = set(decision.business_ops or [])
    mapping = {
        "flight_search": "flights_op",
        "hotel_search": "hotels_op",
        "plan_itinerary": "itinerary_op",
        "attractions_search": "attractions_op",
        "rating_fact_check": "attractions_op",
        "attraction_intro": "attractions_op",
        "compare": "attractions_op",
        "select_attractions": "attractions_op",
    }
    enabled = {mapping[op] for op in business if op in mapping}

    if decision.task_relation == "new_task" and enabled:
        # Rebuild product set from this turn's business ops (no sticky keep).
        rebuilt = {key: "disable" for key in ("flights_op", "hotels_op", "itinerary_op", "attractions_op")}
        for key in enabled:
            rebuilt[key] = "enable"
        # One replace marker triggers merge_product_ops replace-set semantics.
        first = next(iter(enabled))
        rebuilt[first] = "replace"
        # Honor explicit disables from the model.
        for key, val in ops.items():
            if val in {"disable", "remove"}:
                rebuilt[key] = "disable"
            elif val in {"enable", "add"} and key in rebuilt:
                rebuilt[key] = "enable" if key != first else "replace"
        return rebuilt

    if "flight_search" in business and ops["flights_op"] == "keep":
        ops["flights_op"] = "enable"
    if "hotel_search" in business and ops["hotels_op"] == "keep":
        ops["hotels_op"] = "enable"
    if "plan_itinerary" in business and ops["itinerary_op"] == "keep":
        ops["itinerary_op"] = "enable"
    if business & {
        "attractions_search",
        "rating_fact_check",
        "attraction_intro",
        "compare",
        "select_attractions",
    } and ops["attractions_op"] == "keep":
        ops["attractions_op"] = "enable"

    # Refresh / quote-only turns: do not let sticky keep re-enable itinerary execution.
    # travel_intent may still keep historical affinity via keep, but execution_intent
    # (derived from business_ops) is what routing uses.
    if decision.task_relation == "refresh" and business and "plan_itinerary" not in business:
        if ops["itinerary_op"] == "keep":
            ops["itinerary_op"] = "keep"  # context only; execution_intent stays false
        if not (business & ATTRACTION_BUSINESS_OPS) and ops["attractions_op"] == "keep":
            ops["attractions_op"] = "keep"
    return ops


def apply_turn_decision(state: dict, decision: TurnDecision) -> dict[str, Any]:
    """Deterministic state updates from TurnDecision. Returns graph state patch."""
    previous_intent = state.get("travel_intent") or {}
    product_ops = derive_product_ops_from_business(decision)
    # new_task with replace-like ops: rebuild product set
    if decision.task_relation == "new_task":
        replace_ops = dict(product_ops)
        if not any(str(v) == "replace" for v in replace_ops.values()):
            # Soft replace: disable keep→false for products not enabled this turn
            for key, val in list(replace_ops.items()):
                if val == "keep":
                    replace_ops[key] = "disable"
        intent = validate_travel_intent(
            merge_product_ops(previous_intent, replace_ops, intent_source="turn_decision")
        )
    else:
        intent = validate_travel_intent(
            merge_product_ops(previous_intent, product_ops, intent_source="turn_decision")
        )

    brief = dict(state.get("trip_brief") or {})
    constraints = decision.constraints or ConstraintPatch()

    clear_task_temps = decision.task_relation in {"new_task", "cancel_task"} or (
        decision.task_relation == "modify_task"
        and "plan_itinerary" in (decision.business_ops or [])
        and "rating_fact_check" not in (decision.business_ops or [])
        and constraints.clear_scenic_query
    )
    if constraints.clear_scenic_query or (
        clear_task_temps and "rating_fact_check" not in (decision.business_ops or [])
        and constraints.scenic_query is None
    ):
        brief["scenic_query"] = None
    if constraints.clear_destination:
        brief["destination"] = None
        brief["destination_label"] = None

    if decision.task_relation == "new_task":
        # Drop stale fact-check / catalog filters unless this turn re-asserts them.
        if constraints.scenic_query is None and "rating_fact_check" not in (
            decision.business_ops or []
        ):
            brief["scenic_query"] = None
        if constraints.scenic_region is None and "rating_fact_check" not in (
            decision.business_ops or []
        ) and "attractions_search" not in (decision.business_ops or []):
            brief["scenic_region"] = None
        if constraints.scenic_5a_only is None and "attractions_search" not in (
            decision.business_ops or []
        ) and "rating_fact_check" not in (decision.business_ops or []):
            # Keep scenic_5a_only only if attractions_search still wants 5A; else clear.
            if "attractions_search" not in (decision.business_ops or []):
                brief["scenic_5a_only"] = False
                brief["scenic_national"] = False
        brief["last_task_op"] = None
        brief["confirmed"] = False
        # Non-planning catalog/fact turns must not inherit prior trip dates/departure.
        planning_ops = {"plan_itinerary", "flight_search", "hotel_search"}
        ops_set = set(decision.business_ops or [])
        if not (ops_set & planning_ops):
            if constraints.days is None:
                brief["days"] = None
            if constraints.nights is None:
                brief["nights"] = None
            if constraints.departure_city is None:
                brief["departure_city"] = None
            if constraints.start_date is None:
                brief["start_date"] = None
            if constraints.end_date is None:
                brief["end_date"] = None

    # Apply explicit constraint values
    if constraints.destination is not None:
        brief["destination"] = constraints.destination
        brief["destination_label"] = constraints.destination
    if constraints.departure_city is not None:
        brief["departure_city"] = constraints.departure_city
    if constraints.start_date is not None:
        brief["start_date"] = constraints.start_date
    if constraints.end_date is not None:
        brief["end_date"] = constraints.end_date
    if constraints.days is not None:
        brief["days"] = constraints.days
    if constraints.nights is not None:
        brief["nights"] = constraints.nights
    if constraints.travelers is not None:
        brief["travelers"] = constraints.travelers
    if constraints.scenic_query is not None:
        brief["scenic_query"] = constraints.scenic_query
    if constraints.scenic_region is not None:
        brief["scenic_region"] = constraints.scenic_region
    if constraints.scenic_5a_only is not None:
        brief["scenic_5a_only"] = constraints.scenic_5a_only
    if constraints.scenic_national is not None:
        brief["scenic_national"] = constraints.scenic_national
    # City-wide attractions_search: destination scopes the catalog; scenic_query must be a
    # named spot. If the model echoed the city into scenic_query, drop it to avoid exact-match.
    if (
        "attractions_search" in (decision.business_ops or [])
        and "rating_fact_check" not in (decision.business_ops or [])
        and brief.get("scenic_query")
        and brief.get("destination")
        and _norm_place(brief.get("scenic_query")) == _norm_place(brief.get("destination"))
    ):
        brief["scenic_query"] = None
    if constraints.interests is not None:
        brief["interests"] = constraints.interests
    if constraints.pace is not None:
        brief["pace"] = constraints.pace
    if constraints.hotel_budget_per_night is not None:
        brief["hotel_budget_per_night"] = constraints.hotel_budget_per_night
    if constraints.hotel_budget_currency is not None:
        brief["hotel_budget_currency"] = constraints.hotel_budget_currency
    if constraints.hotel_area is not None:
        brief["hotel_area"] = constraints.hotel_area

    brief["language"] = decision.language
    # Map primary business op for legacy readers (not authoritative).
    primary = None
    for op in decision.business_ops or []:
        if op != "none":
            primary = op
            break
    brief["last_task_op"] = _business_to_legacy_task_op(primary, decision.task_relation)

    decision_payload = decision.model_dump()
    # Per-turn execution products — routing / gates must use this, not sticky travel_intent.
    decision_payload["execution_intent"] = execution_intent_from_ops(decision.business_ops)
    decision_payload["business_ops"] = [
        op for op in (decision.business_ops or []) if op and op != "none"
    ]
    updates: dict[str, Any] = {
        "turn_decision": decision_payload,
        "travel_intent": intent,
        "trip_brief": brief,
        "error_message": None,
    }

    # History result sets are evidence, not a default search/selection scope.
    # New tasks clear temporary selection unless this turn explicitly selects or refs sets.
    if decision.task_relation in {"new_task", "cancel_task"}:
        refs = list(decision.ref_result_set_ids or [])
        keeps_selection = bool(refs) or "select_attractions" in (decision.business_ops or [])
        if not keeps_selection:
            from smartflight.services.attraction_memory import empty_selection

            updates["attraction_selection"] = empty_selection()
            updates["pending_clarification"] = None
            brief["pending_clarification"] = None
            updates["trip_brief"] = brief

    if decision.act in {"refuse", "chitchat"}:
        msg = decision.clarify_question or (
            "我可以帮您查机票、酒店、景点和行程规划。"
            if decision.language == "zh"
            else "I can help with flights, hotels, attractions, and itineraries."
        )
        updates["error_message"] = msg
        updates["trip_clarification"] = {
            "needed_fields": [],
            "question": msg,
            "phase": "idle",
            "can_plan": False,
            "action": "discuss",
        }
        return updates

    if decision.act == "clarify" and decision.clarify_question:
        updates["trip_clarification"] = {
            "needed_fields": list(decision.ambiguities or ["intent"]),
            "question": decision.clarify_question,
            "phase": "constraints",
            "can_plan": False,
            "action": "discuss",
        }

    if decision.pending_action == "cancel" or decision.task_relation == "cancel_task":
        updates["pending_clarification"] = None
        brief["pending_clarification"] = None
        updates["trip_brief"] = brief
    elif decision.pending_action == "supersede":
        updates["pending_clarification"] = None
        brief["pending_clarification"] = None
        updates["trip_brief"] = brief

    return updates


def _business_to_legacy_task_op(business_op: str | None, relation: str) -> str | None:
    if relation == "cancel_task":
        return "cancel_task"
    if relation == "answer_clarification":
        return "answer_clarification"
    if relation == "refresh":
        return "refresh"
    if relation == "discuss_results":
        return "discuss_results"
    mapping = {
        "rating_fact_check": "fact_check",
        "compare": "compare",
        "select_attractions": "select_attractions",
        "plan_itinerary": "plan_itinerary",
        "attractions_search": "new_task",
        "flight_search": "new_task",
        "hotel_search": "new_task",
        "attraction_intro": "assist",
    }
    if business_op in mapping:
        return mapping[business_op]
    if relation == "new_task":
        return "new_task"
    if relation == "modify_task":
        return "modify_task"
    if relation == "continue_task":
        return "continue_task"
    return relation


def business_ops(state: dict) -> set[str]:
    decision = state.get("turn_decision") or {}
    if isinstance(decision, TurnDecision):
        return {str(x) for x in (decision.business_ops or []) if x and x != "none"}
    return {str(x) for x in (decision.get("business_ops") or []) if x and x != "none"}


def execution_intent_from_ops(ops: set[str] | list[str] | None) -> dict[str, bool]:
    """Derive THIS-turn execution flags from business_ops only (never sticky travel_intent)."""
    active = {str(x) for x in (ops or []) if x and x != "none"}
    return {
        "wants_flights": "flight_search" in active,
        "wants_hotels": "hotel_search" in active,
        "wants_itinerary": "plan_itinerary" in active,
        "wants_attractions": bool(active & ATTRACTION_BUSINESS_OPS),
    }


def turn_execution_intent(state: dict) -> dict[str, bool]:
    """Authoritative per-turn execution products for routing / gates / response scoping."""
    decision = state.get("turn_decision") or {}
    if isinstance(decision, dict) and isinstance(decision.get("execution_intent"), dict):
        raw = decision["execution_intent"]
        return {
            "wants_flights": bool(raw.get("wants_flights")),
            "wants_hotels": bool(raw.get("wants_hotels")),
            "wants_itinerary": bool(raw.get("wants_itinerary")),
            "wants_attractions": bool(raw.get("wants_attractions")),
        }
    return execution_intent_from_ops(business_ops(state))


def turn_wants_exact_scenic_query(state: dict) -> bool:
    """Exact name lookup only for fact-check / intro / compare — not city-wide catalog lists."""
    ops = business_ops(state)
    return bool(ops & {"rating_fact_check", "attraction_intro", "compare"})


def _norm_place(value: str | None) -> str:
    text = (value or "").strip().lower()
    for suffix in ("市", "省", "县", "区", "州", "城"):
        if text.endswith(suffix) and len(text) > len(suffix):
            text = text[: -len(suffix)]
    return text
