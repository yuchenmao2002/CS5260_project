"""Tool worker threads must inherit Trace ContextVar for internal LLM accounting."""

from smartflight.agent.react_tools import execute_tool_calls
from smartflight.services import trace as trace_svc


def test_tool_workers_propagate_trace_context(monkeypatch):
    def fake_plan(args, state):
        trace_svc.emit("llm_started", status="running", model="x", scope="internal")
        trace_svc.emit("llm_completed", status="success", model="x", scope="internal", input_tokens=11, output_tokens=2)
        return {"status": "ok", "tool": "plan_itinerary", "itinerary": {"days": [{"day": 1}]}}

    monkeypatch.setitem(
        __import__("smartflight.agent.react_tools", fromlist=["_RUNNERS"])._RUNNERS,
        "plan_itinerary",
        fake_plan,
    )
    bag = trace_svc.start_turn(conversation_id="c", thread_id="t")
    results = execute_tool_calls(
        [{"id": "1", "name": "plan_itinerary", "arguments": {"destination": "杭州", "duration_days": 2}}],
        {"trip_context": {}, "executed_calls": []},
    )
    summary = trace_svc.finish_turn(status="success")
    assert results[0]["status"] == "ok"
    assert bag["internal_llm_calls"] == 1 or (summary and summary.get("internal_llm_calls") == 1)
    assert any(e.get("scope") == "internal" and e.get("event_type") == "llm_completed" for e in (summary or {}).get("events") or [])
