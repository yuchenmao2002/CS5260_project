"""Thin scope gate — overall intent comes from understand_turn (TurnDecision)."""

from __future__ import annotations

import logging

from smartflight.agent.state import AgentState
from smartflight.services.intent_validate import has_any_product
from smartflight.services.progress import emit_progress, raise_if_progress_cancelled

logger = logging.getLogger(__name__)


def intent_guardrail_node(state: AgentState) -> AgentState:
    """Honor TurnDecision; do not re-classify products here."""
    raise_if_progress_cancelled(state.get("progress_id"))
    emit_progress(
        state.get("progress_id"),
        "checking_intent",
        "Checking service scope for this turn...",
    )
    raise_if_progress_cancelled(state.get("progress_id"))

    decision = state.get("turn_decision") or {}
    if not isinstance(decision, dict):
        decision = {}
    act = decision.get("act")
    in_scope = decision.get("in_scope", True)
    language = decision.get("language") or "en"

    if act in {"refuse", "chitchat"} or in_scope is False:
        msg = decision.get("clarify_question") or state.get("error_message")
        if not msg:
            msg = (
                "我可以帮您查机票、酒店、景点和行程规划。请告诉我您想去哪里。"
                if language == "zh"
                else (
                    "I can help with flights, hotels, attractions, and itineraries. "
                    "Tell me where you want to go."
                )
            )
        logger.info(
            "Intent guardrail closed turn",
            extra={"act": act, "in_scope": in_scope},
        )
        # Return deltas only — never echo full state (avoids clobbering parallel writes).
        return {"error_message": msg}

    # clarify / execute / answer_direct continue; keep travel_intent from apply_turn_decision
    travel_intent = state.get("travel_intent") or {}
    if act == "clarify" and not has_any_product(travel_intent):
        # Still allow extract_trip to persist clarification; do not hard-block.
        return {"error_message": None}

    logger.info(
        "Intent guardrail passed",
        extra={
            "act": act,
            "ops": ",".join(decision.get("business_ops") or []),
            "relation": decision.get("task_relation"),
        },
    )
    return {"error_message": None}
