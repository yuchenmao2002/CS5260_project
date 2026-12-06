import logging

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from smartflight.agent.extract_preference import extract_preference_node
from smartflight.agent.extract_query import extract_query_node
from smartflight.agent.extract_trip import extract_trip_node
from smartflight.agent.filter_flights import filter_flights_node
from smartflight.agent.guardrail import intent_guardrail_node
from smartflight.agent.plan_trip import plan_trip_node
from smartflight.agent.search_flights import search_flights_node
from smartflight.agent.search_hotels_node import search_hotels_node
from smartflight.agent.state import AgentState
from smartflight.agent.understand_turn import understand_turn_node
from smartflight.services.turn_decision import (
    ATTRACTION_BUSINESS_OPS,
    HISTORY_LIMIT,
    ITINERARY_BUSINESS_OPS,
    business_ops,
    turn_execution_intent,
)

logger = logging.getLogger(__name__)


def route_after_guardrail(state: AgentState) -> str:
    """If the intent is irrelevant / chitchat handled, terminate; else extract slots."""
    if state.get("error_message"):
        decision = state.get("turn_decision") or {}
        act = decision.get("act") if isinstance(decision, dict) else None
        if act in {"refuse", "chitchat"}:
            return "end"
        # clarify from understand_turn may still need extract_trip to persist pending.
        if act == "clarify":
            return "dispatch_extractions"
        return "end"
    return "dispatch_extractions"


def _trip_action(state: AgentState) -> str | None:
    clarification = state.get("trip_clarification") or {}
    action = clarification.get("action")
    return action if isinstance(action, str) else None


def dispatch_extractions(state: AgentState) -> dict:
    return {}


def join_extractions(state: AgentState) -> dict:
    """
    Wait for parallel extractions, then append a single history record for this turn.
    """
    history = list(state.get("history") or [])
    history.append(
        {
            "user_input": state.get("user_input"),
            "flight_query": state.get("flight_query"),
            "clarification": state.get("clarification"),
            "flight_preference": state.get("flight_preference"),
            "trip_brief": state.get("trip_brief"),
            "trip_clarification": state.get("trip_clarification"),
            "turn_decision": state.get("turn_decision"),
        }
    )
    return {"history": history[-HISTORY_LIMIT:]}


def route_after_extraction(state: AgentState) -> list[str] | str:
    """Fan out tools from THIS-turn business_ops / execution_intent only.

    Sticky travel_intent is conversational context — never an automatic execution trigger.
    """
    decision = state.get("turn_decision") or {}
    act = decision.get("act") if isinstance(decision, dict) else None
    if act in {"refuse", "chitchat"}:
        return "end"

    ops = business_ops(state)
    execution = turn_execution_intent(state)
    action = _trip_action(state)
    task_relation = decision.get("task_relation") if isinstance(decision, dict) else None

    # Clarifying questions: do not run tools (except when act is execute).
    if action == "discuss" and act == "clarify":
        return "end"
    if act == "clarify" and not ops:
        return "end"

    # Discuss-results / hold without executable ops → end.
    if action == "discuss" and not ops:
        return "end"
    if action == "hold" and not ops:
        return "end"

    clarification = state.get("clarification") or {}
    flights_blocked = bool(clarification) and not clarification.get("can_search", True)

    run_flights = bool(execution["wants_flights"]) or ("flight_search" in ops)
    run_hotels = bool(execution["wants_hotels"]) or ("hotel_search" in ops)
    run_plan = bool(execution["wants_itinerary"]) or bool(ops & (ITINERARY_BUSINESS_OPS | ATTRACTION_BUSINESS_OPS))

    # Confirmation / ready turn: only execute products that this turn's ops requested.
    # Never revive sticky wants_itinerary just because action == plan.
    if action == "plan" and not ops and task_relation in {None, "continue_task", "answer_clarification"}:
        # Legacy confirm without ops: allow hotels/flights/plan only if execution flags set.
        # If execution is empty, do nothing (prevents silent replan).
        pass

    if state.get("error_message") and act not in {None, "execute", "answer_direct"}:
        next_err: list[str] = []
        if run_hotels:
            next_err.append("search_hotels")
        if run_plan:
            next_err.append("plan_trip")
        if next_err:
            return next_err if len(next_err) > 1 else next_err[0]
        return "end"

    # Independent gates: missing flight slots must not block hotels / itinerary.
    next_nodes: list[str] = []
    if run_flights and not flights_blocked and state.get("flight_query"):
        next_nodes.append("search_flights")
    if run_hotels:
        # Hotels may run once trip discussion reached plan/hold OR ops explicitly request
        # hotel_search (refresh) even when trip_clarification is stale.
        if action in {"plan", "hold", None} or "hotel_search" in ops or task_relation == "refresh":
            next_nodes.append("search_hotels")
    if run_plan:
        if action in {"plan", "hold", None, "discuss"} or task_relation in {
            "refresh",
            "modify_task",
            "continue_task",
            "answer_clarification",
            "new_task",
        }:
            # Attraction fact-check / compare can run under discuss; itinerary build needs plan/hold
            # or explicit plan_itinerary op.
            if "plan_itinerary" in ops and action == "discuss" and act != "execute":
                pass
            else:
                next_nodes.append("plan_trip")

    seen: set[str] = set()
    ordered = []
    for name in next_nodes:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    if not ordered:
        return "end"
    return ordered if len(ordered) > 1 else ordered[0]


def route_after_flights(state: AgentState) -> str:
    """Compatibility shim — flights no longer chain into plan_trip."""
    return "end"


builder = StateGraph(AgentState)
builder.add_node("understand_turn", understand_turn_node)
builder.add_node("intent_guardrail", intent_guardrail_node)
builder.add_node("dispatch_extractions", dispatch_extractions)
builder.add_node("extract_query", extract_query_node)
builder.add_node("extract_preference", extract_preference_node)
builder.add_node("extract_trip", extract_trip_node)
builder.add_node("join_extractions", join_extractions)
builder.add_node("search_flights", search_flights_node)
builder.add_node("filter_flights", filter_flights_node)
builder.add_node("search_hotels", search_hotels_node)
builder.add_node("plan_trip", plan_trip_node)

builder.add_edge(START, "understand_turn")
builder.add_edge("understand_turn", "intent_guardrail")
builder.add_conditional_edges(
    "intent_guardrail",
    route_after_guardrail,
    {
        "end": END,
        "dispatch_extractions": "dispatch_extractions",
    },
)

builder.add_edge("dispatch_extractions", "extract_query")
builder.add_edge("dispatch_extractions", "extract_preference")
builder.add_edge("dispatch_extractions", "extract_trip")
builder.add_edge("extract_query", "join_extractions")
builder.add_edge("extract_preference", "join_extractions")
builder.add_edge("extract_trip", "join_extractions")
builder.add_conditional_edges(
    "join_extractions",
    route_after_extraction,
    {
        "end": END,
        "search_flights": "search_flights",
        "search_hotels": "search_hotels",
        "plan_trip": "plan_trip",
    },
)

builder.add_edge("search_flights", "filter_flights")
builder.add_edge("filter_flights", END)
builder.add_edge("search_hotels", END)
builder.add_edge("plan_trip", END)

memory = MemorySaver(serde=JsonPlusSerializer())
graph = builder.compile(checkpointer=memory)


if __name__ == "__main__":
    thread_config = {"configurable": {"thread_id": "multi_turn_test_session"}}

    def run_test_turn(turn_name: str, user_input: str):
        print(f"\n{'=' * 15} {turn_name} {'=' * 15}")
        print(f"User input: {user_input}")

        current_input = {
            "user_input": user_input,
            "user_context": {"location": "Singapore"},
        }
        result_state = graph.invoke(current_input, thread_config)

        if result_state.get("error_message"):
            print(f"[System blocked/error]: {result_state['error_message']}")
            return

        print("[Agent merged state]:")
        print(f"[TurnDecision] {result_state.get('turn_decision')}")
        query = result_state.get("flight_query", {}) or {}
        print(f"[Query] origin: {query.get('from_airport')}")
        print(f"[Query] destinations: {query.get('to_airports')}")

    run_test_turn("turn 1: unrelated intent", "I want to learn cooking.")
    run_test_turn("turn 2: destination", "Actually, I want a flight to Tokyo.")
