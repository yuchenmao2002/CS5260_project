"""Authoritative per-turn semantic understanding node."""

from __future__ import annotations

import logging

from smartflight.agent.state import AgentState
from smartflight.services.progress import emit_progress, raise_if_progress_cancelled
from smartflight.services.turn_decision import (
    apply_turn_decision,
    fallback_turn_decision,
    understand_turn_llm,
)

logger = logging.getLogger(__name__)


def understand_turn_node(state: AgentState) -> dict:
    raise_if_progress_cancelled(state.get("progress_id"))
    emit_progress(
        state.get("progress_id"),
        "checking_intent",
        "Understanding this turn in full conversation context...",
    )
    raise_if_progress_cancelled(state.get("progress_id"))

    decision = understand_turn_llm(state)
    if decision is None:
        decision = fallback_turn_decision(state)
        logger.info(
            "TurnDecision fallback used",
            extra={"act": decision.act, "relation": decision.task_relation},
        )
    else:
        logger.info(
            "TurnDecision ready",
            extra={
                "act": decision.act,
                "relation": decision.task_relation,
                "ops": ",".join(decision.business_ops or []),
                "language": decision.language,
            },
        )

    updates = apply_turn_decision(state, decision)
    return updates
