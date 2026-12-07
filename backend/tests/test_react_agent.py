"""ReAct graph: tool calls are the only execution signal."""

from __future__ import annotations

import json
from types import SimpleNamespace

from smartflight.agent.agent import graph, route_after_reason
from smartflight.agent.react_tools import MAX_TOOL_ROUNDS, call_signature, execute_tool_calls


class _Fn:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _Call:
    def __init__(self, call_id, name, arguments):
        self.id = call_id
        self.function = _Fn(name, arguments)


class _Msg:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _Resp:
    def __init__(self, message):
        self.choices = [type("Choice", (), {"message": message})()]


class _Client:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def chat(self):
        return self

    @property
    def completions(self):
        return self

    def create(self, **kwargs):
        self.calls += 1
        assert self.script, "LLM called more times than scripted"
        item = self.script.pop(0)
        if item.get("tools") is False:
            assert kwargs.get("tools") is None
        return _Resp(
            _Msg(
                content=item.get("content"),
                tool_calls=item.get("tool_calls"),
            )
        )


def _tool(name, args, call_id="c1"):
    return _Call(call_id, name, json.dumps(args))


def test_duplicate_tool_signature_is_not_executed_twice():
    state = {"trip_context": {}, "user_preferences": {}, "executed_calls": []}
    args = {"place": "四川", "only_5a": True}
    calls = [
        {"id": "a", "name": "query_attractions", "arguments": args},
        {"id": "b", "name": "query_attractions", "arguments": dict(args)},
    ]
    ran = []

    def runner(payload, _state):
        ran.append(payload)
        return {"status": "ok", "tool": "query_attractions", "attractions": [{"name": "九寨沟"}]}

    from smartflight.agent import react_tools

    react_tools._RUNNERS["query_attractions"] = runner
    try:
        results = execute_tool_calls(calls, state)
    finally:
        from smartflight.services.scenic_5a import search_scenic_5a

        def real(payload, tool_state):
            return react_tools.run_query_attractions(payload, tool_state)

        react_tools._RUNNERS["query_attractions"] = react_tools.run_query_attractions
    assert len(ran) == 1
    assert results[1]["status"] == "skipped"
    assert call_signature("query_attractions", args) == call_signature("query_attractions", dict(args))


def test_budget_blocks_a_third_tool_round():
    assert route_after_reason(
        {"messages": [{"role": "assistant", "pending_tool_calls": [{"name": "search_flights"}]}], "tool_rounds": MAX_TOOL_ROUNDS}
    ) == "end"


def test_multiturn_tools_follow_model_calls_only(monkeypatch):
    recorded = []

    def flights(args, state):
        recorded.append(("search_flights", args, state.get("user_preferences")))
        return {
            "status": "ok",
            "tool": "search_flights",
            "flights": [{"quoteStatus": "live_quote", "price": 880, "dataMode": "live_flight_quote"}],
            "flight_query": {"from_airport": "PEK", "to_airports": ["CTU"]},
            "trip_context_patch": {"origin": "北京", "destination": "成都", "travelers": 1},
        }

    def hotels(args, state):
        recorded.append(("search_hotels", args))
        return {
            "status": "ok",
            "tool": "search_hotels",
            "hotels": [{"name": "Chengdu Hotel"}],
            "trip_context_patch": {"destination": args.get("destination")},
        }

    def plan(args, state):
        recorded.append(("plan_itinerary", args))
        return {
            "status": "ok",
            "tool": "plan_itinerary",
            "itinerary": {"destination": args.get("destination"), "days": []},
            "trip_context_patch": {"destination": args.get("destination")},
        }

    from smartflight.agent import react_tools

    monkeypatch.setitem(react_tools._RUNNERS, "search_flights", flights)
    monkeypatch.setitem(react_tools._RUNNERS, "search_hotels", hotels)
    monkeypatch.setitem(react_tools._RUNNERS, "plan_itinerary", plan)
    monkeypatch.setattr("smartflight.agent.agent.settings", SimpleNamespace(llm_enabled=True))

    script = [
        {
            "tool_calls": [
                _tool("plan_itinerary", {"destination": "成都", "days": 3, "update_trip": True}, "p1"),
            ]
        },
        {"content": "三日行程已放在卡片里。", "tools": False},
        {
            "tool_calls": [
                _tool(
                    "search_flights",
                    {"origin": "北京", "destination": "成都", "departure_date": "2026-12-15", "passengers": 1},
                    "f1",
                ),
                _tool(
                    "search_hotels",
                    {"destination": "成都", "check_in": "2026-12-15", "check_out": "2026-12-17"},
                    "h1",
                ),
            ]
        },
        {"content": "机票和酒店结果如下。", "tools": False},
        {"content": "好的，有需要再叫我。"},
        {
            "tool_calls": [
                _tool(
                    "search_flights",
                    {"origin": "北京", "destination": "成都", "departure_date": "2026-12-15"},
                    "f2",
                )
            ]
        },
        {"content": "已重新查询机票。", "tools": False},
        {"content": "你好，我可以帮你查行程、机票、酒店和景区。"},
    ]
    client = _Client(script)

    class _Holder:
        chat = client
        completions = client

        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            return client.create(**kwargs)

    holder = _Holder()
    monkeypatch.setattr("smartflight.agent.agent.get_llm_client", lambda: holder)

    first = graph.invoke(
        {"user_input": "帮我规划成都三日游", "session_id": "react-a", "user_context": {}},
        config={"configurable": {"thread_id": "react-session-a"}},
    )
    assert [item[0] for item in recorded] == ["plan_itinerary"]
    assert first["result_store"]["this_turn"]["tools"] == ["plan_itinerary"]
    assert "flights" not in first["result_store"]["this_turn"]
    assert first["trip_context"]["destination"] == "成都"

    recorded.clear()
    second = graph.invoke(
        {"user_input": "我从北京出发，查机票和酒店", "session_id": "react-a", "user_context": {}},
        config={"configurable": {"thread_id": "react-session-a"}},
    )
    assert sorted(item[0] for item in recorded) == ["search_flights", "search_hotels"]
    assert second["result_store"]["this_turn"]["tools"] == ["search_flights", "search_hotels"]
    assert "itinerary" not in second["result_store"]["this_turn"]
    assert second["result_store"]["itinerary"]["destination"] == "成都"

    recorded.clear()
    third = graph.invoke(
        {"user_input": "好", "session_id": "react-a", "user_context": {}},
        config={"configurable": {"thread_id": "react-session-a"}},
    )
    assert recorded == []
    assert third["result_store"]["this_turn"] == {}

    recorded.clear()
    fourth = graph.invoke(
        {"user_input": "机票再查一次", "session_id": "react-a", "user_context": {}},
        config={"configurable": {"thread_id": "react-session-a"}},
    )
    assert [item[0] for item in recorded] == ["search_flights"]
    assert fourth["result_store"]["this_turn"]["tools"] == ["search_flights"]

    other = graph.invoke(
        {"user_input": "只是打个招呼", "session_id": "react-b", "user_context": {}},
        config={"configurable": {"thread_id": "react-session-b"}},
    )
    texts = " ".join(msg.get("content") or "" for msg in other["messages"])
    assert "成都" not in texts
    assert client.calls == 8


def _install(monkeypatch, script, runners=None):
    from smartflight.agent import react_tools

    for name, runner in (runners or {}).items():
        monkeypatch.setitem(react_tools._RUNNERS, name, runner)
    monkeypatch.setattr("smartflight.agent.agent.settings", SimpleNamespace(llm_enabled=True))
    client = _Client(script)
    monkeypatch.setattr(
        "smartflight.agent.agent.get_llm_client",
        lambda: SimpleNamespace(chat=client),
    )
    return client


def test_budget_strips_extra_tool_calls_and_still_replies(monkeypatch):
    ran = []

    def flights(args, state):
        ran.append(args)
        return {
            "status": "unavailable",
            "tool": "search_flights",
            "message": "google_blocked",
            "flights": [],
            "requires_follow_up": False,
            "html": "<html>raw</html>",
        }

    client = _install(
        monkeypatch,
        [
            {"tool_calls": [_tool("search_flights", {"origin": "北京", "destination": "成都", "departure_date": "2026-12-15"}, "f1")]},
            {"content": "", "tools": False, "tool_calls": [_tool("search_flights", {"origin": "北京", "destination": "成都", "departure_date": "2026-12-15"}, "f2")]},
            {"content": "Google 被拦截，这次没有报价。", "tools": False},
        ],
        {"search_flights": flights},
    )
    result = graph.invoke(
        {"user_input": "查北京到成都的机票", "session_id": "budget", "user_context": {}},
        config={"configurable": {"thread_id": "react-budget"}},
    )
    assert ran == [{"origin": "北京", "destination": "成都", "departure_date": "2026-12-15"}]
    assert client.calls == 3
    reply = [msg for msg in result["messages"] if msg.get("role") == "assistant" and not msg.get("tool_calls")][-1]
    assert "没有报价" in reply["content"]
    paired = {msg.get("tool_call_id") for msg in result["messages"] if msg.get("role") == "tool"}
    for msg in result["messages"]:
        for call in msg.get("tool_calls") or []:
            assert call["id"] in paired
    tool_body = next(msg["content"] for msg in result["messages"] if msg.get("role") == "tool")
    assert "raw" not in tool_body
    assert "google_blocked" in tool_body


def test_clarification_resumes_from_history_without_pending_action(monkeypatch):
    ran = []

    def flights(args, state):
        ran.append(dict(args))
        if not args.get("departure_date"):
            return {
                "status": "needs_input",
                "tool": "search_flights",
                "missing": ["departure_date"],
                "provided": {"origin": args.get("origin"), "destination": args.get("destination")},
                "requires_follow_up": False,
            }
        return {"status": "ok", "tool": "search_flights", "flights": [{"price": 1}], "flight_query": {"from_airport": "PEK"}}

    client = _install(
        monkeypatch,
        [
            {"tool_calls": [_tool("search_flights", {"origin": "北京", "destination": "成都"}, "c1")]},
            {"content": "哪天出发？", "tools": False},
            {"tool_calls": [_tool("search_flights", {"origin": "北京", "destination": "成都", "departure_date": "2026-12-15"}, "c2")]},
            {"content": "已查到机票。", "tools": False},
        ],
        {"search_flights": flights},
    )
    asked = graph.invoke(
        {"user_input": "查北京到成都的机票", "session_id": "clarify", "user_context": {}},
        config={"configurable": {"thread_id": "react-clarify"}},
    )
    assert asked["pending_action"] is None
    tool_msg = next(msg for msg in asked["messages"] if msg.get("role") == "tool")
    body = json.loads(tool_msg["content"])
    assert body["missing"] == ["departure_date"]
    assert body["provided"]["destination"] == "成都"
    resumed = graph.invoke(
        {"user_input": "12月15日", "session_id": "clarify", "user_context": {}},
        config={"configurable": {"thread_id": "react-clarify"}},
    )
    assert ran[1]["departure_date"] == "2026-12-15"
    assert resumed["result_store"]["this_turn"]["tools"] == ["search_flights"]
    assert client.calls == 4


def test_three_independent_tools_stay_in_one_batch(monkeypatch):
    ran = []

    def record(name):
        def runner(args, state):
            ran.append(name)
            payload = {"status": "ok", "tool": name, "requires_follow_up": False}
            if name == "plan_itinerary":
                payload["itinerary"] = {"destination": args.get("destination")}
                payload["trip_context_patch"] = {"destination": args.get("destination")}
            if name == "search_flights":
                payload["flights"] = [{"price": 1}]
                payload["flight_query"] = {"from_airport": "PEK"}
            if name == "search_hotels":
                payload["hotels"] = [{"name": "Chengdu Hotel"}]
            return payload

        return runner

    client = _install(
        monkeypatch,
        [
            {
                "tool_calls": [
                    _tool("plan_itinerary", {"destination": "成都", "update_trip": True}, "p"),
                    _tool("search_flights", {"origin": "北京", "destination": "成都", "departure_date": "2026-12-15"}, "f"),
                    _tool("search_hotels", {"destination": "成都", "check_in": "2026-12-15", "check_out": "2026-12-17"}, "h"),
                ]
            },
            {"content": "行程、机票和酒店都在下面。", "tools": False},
        ],
        {
            "plan_itinerary": record("plan_itinerary"),
            "search_flights": record("search_flights"),
            "search_hotels": record("search_hotels"),
        },
    )
    result = graph.invoke(
        {"user_input": "规划成都行程，并查机票和酒店", "session_id": "three", "user_context": {}},
        config={"configurable": {"thread_id": "react-three"}},
    )
    assert sorted(ran) == ["plan_itinerary", "search_flights", "search_hotels"]
    assert client.calls == 2
    assert result["trip_context"]["destination"] == "成都"


def test_same_type_calls_keep_separate_results_and_request_order(monkeypatch):
    import time

    def flights(args, state):
        if args.get("origin") == "北京":
            time.sleep(0.05)
            state["trip_context"]["leaked"] = True
        return {
            "status": "ok",
            "tool": "search_flights",
            "flights": [{"price": 1, "summary": args.get("origin")}],
            "flight_query": {"from_airport": "PEK" if args.get("origin") == "北京" else "SHA"},
            "trip_context_patch": {"origin": args.get("origin"), "destination": "成都"},
            "requires_follow_up": False,
        }

    _install(
        monkeypatch,
        [
            {
                "tool_calls": [
                    _tool("search_flights", {"origin": "北京", "destination": "成都", "departure_date": "2026-12-15", "update_trip": True}, "a"),
                    _tool("search_flights", {"origin": "上海", "destination": "成都", "departure_date": "2026-12-15"}, "b"),
                ]
            },
            {"content": "两个出发地都查了。", "tools": False},
        ],
        {"search_flights": flights},
    )
    result = graph.invoke(
        {
            "user_input": "比较北京和上海出发到成都的机票",
            "session_id": "compare",
            "user_context": {},
            "trip_context": {"origin": "北京", "destination": "成都"},
        },
        config={"configurable": {"thread_id": "react-compare"}},
    )
    calls = result["result_store"]["this_turn"]["calls"]
    assert [item["id"] for item in calls] == ["a", "b"]
    assert [item["flight_query"]["from_airport"] for item in calls] == ["PEK", "SHA"]
    assert [card["tool_call_id"] for card in result["result_store"]["this_turn"]["flights"]] == ["a", "b"]
    assert result["trip_context"]["origin"] == "北京"
    assert "leaked" not in result["trip_context"]


def test_temporary_args_do_not_overwrite_facts_or_preferences(monkeypatch):
    def flights(args, state):
        return {
            "status": "ok",
            "tool": "search_flights",
            "flights": [],
            "trip_context_patch": {"origin": "上海", "destination": "东京"},
            "preference_patch": {"direct_only": True},
        }

    def hotels(args, state):
        return {
            "status": "ok",
            "tool": "search_hotels",
            "hotels": [],
            "preference_patch": {"hotel_area": args.get("area")},
        }

    _install(
        monkeypatch,
        [
            {
                "tool_calls": [
                    _tool("search_flights", {"origin": "上海", "destination": "东京", "departure_date": "2026-12-15"}, "f"),
                    _tool("search_hotels", {"destination": "成都", "check_in": "2026-12-15", "check_out": "2026-12-17", "area": "春熙路"}, "h"),
                ]
            },
            {"content": "这只是一次比较。", "tools": False},
        ],
        {"search_flights": flights, "search_hotels": hotels},
    )
    result = graph.invoke(
        {
            "user_input": "如果改从上海出发去东京呢，酒店先看春熙路",
            "session_id": "temp",
            "user_context": {},
            "trip_context": {"origin": "北京", "destination": "成都"},
            "user_preferences": {"pace": "relaxed", "hotel_area": "宽窄巷子"},
        },
        config={"configurable": {"thread_id": "react-temp"}},
    )
    assert result["trip_context"]["origin"] == "北京"
    assert result["trip_context"]["destination"] == "成都"
    assert result["user_preferences"]["pace"] == "relaxed"
    assert result["user_preferences"]["hotel_area"] == "宽窄巷子"


def test_explicit_preference_is_saved_only_when_flagged(monkeypatch):
    def plan(args, state):
        return {
            "status": "ok",
            "tool": "plan_itinerary",
            "itinerary": {"destination": "成都"},
            "trip_context_patch": {"destination": "成都", "days": 3},
            "preference_patch": {"pace": "packed"},
        }

    _install(
        monkeypatch,
        [
            {"tool_calls": [_tool("plan_itinerary", {"destination": "成都", "pace": "packed", "save_preference": True, "update_trip": True}, "p")]},
            {"content": "已按紧凑节奏保存。", "tools": False},
        ],
        {"plan_itinerary": plan},
    )
    result = graph.invoke(
        {
            "user_input": "以后都按紧凑节奏，这趟去成都",
            "session_id": "pref",
            "user_context": {},
            "user_preferences": {"pace": "relaxed"},
        },
        config={"configurable": {"thread_id": "react-pref"}},
    )
    assert result["user_preferences"]["pace"] == "packed"
    assert result["trip_context"]["destination"] == "成都"


def test_tool_exception_still_pairs_a_tool_message(monkeypatch):
    def boom(args, state):
        raise RuntimeError("boom")

    _install(
        monkeypatch,
        [
            {"tool_calls": [_tool("search_hotels", {"destination": "成都", "check_in": "2026-12-15", "check_out": "2026-12-17"}, "h")]},
            {"content": "酒店查询失败了。", "tools": False},
        ],
        {"search_hotels": boom},
    )
    result = graph.invoke(
        {"user_input": "查酒店", "session_id": "boom", "user_context": {}},
        config={"configurable": {"thread_id": "react-boom"}},
    )
    tool_msg = next(msg for msg in result["messages"] if msg.get("role") == "tool")
    assert tool_msg["tool_call_id"] == "h"
    assert "unavailable" in tool_msg["content"]


def test_old_checkpoint_migrates_once_and_sessions_stay_isolated(monkeypatch):
    _install(
        monkeypatch,
        [
            {"content": "继续成都的安排。"},
            {"content": "还需要我查什么？"},
            {"content": "你好。"},
        ],
    )
    first = graph.invoke(
        {
            "user_input": "继续",
            "session_id": "old-a",
            "user_context": {},
            "history": [{"user_input": "去成都", "assistant_reply": "好的，成都"}],
            "trip_brief": {"destination": "成都", "pace": "relaxed"},
        },
        config={"configurable": {"thread_id": "react-old-a"}},
    )
    assert first["history_migrated"] is True
    assert first["trip_context"]["destination"] == "成都"
    assert first["user_preferences"]["pace"] == "relaxed"
    second = graph.invoke(
        {
            "user_input": "还有吗",
            "session_id": "old-a",
            "user_context": {},
            "history": [{"user_input": "去成都", "assistant_reply": "好的，成都"}],
            "trip_brief": {"destination": "上海", "pace": "packed"},
        },
        config={"configurable": {"thread_id": "react-old-a"}},
    )
    text = " ".join(msg.get("content") or "" for msg in second["messages"])
    assert text.count("去成都") == 1
    assert second["trip_context"]["destination"] == "成都"
    assert second["user_preferences"]["pace"] == "relaxed"
    other = graph.invoke(
        {"user_input": "你好", "session_id": "old-b", "user_context": {}},
        config={"configurable": {"thread_id": "react-old-b"}},
    )
    other_text = " ".join(msg.get("content") or "" for msg in other["messages"])
    assert "成都" not in other_text


def test_follow_up_tool_runs_only_when_a_result_requires_it(monkeypatch):
    ran = []

    def flights(args, state):
        ran.append(args.get("origin"))
        return {"status": "ok", "tool": "search_flights", "flights": [], "requires_follow_up": True}

    client = _install(
        monkeypatch,
        [
            {"tool_calls": [_tool("search_flights", {"origin": "北京", "destination": "成都", "departure_date": "2026-12-15"}, "f1")]},
            {"tool_calls": [_tool("search_hotels", {"destination": "成都", "check_in": "2026-12-15", "check_out": "2026-12-17"}, "h1")]},
            {"content": "机票之后补了酒店。", "tools": False},
        ],
        {
            "search_flights": flights,
            "search_hotels": lambda args, state: ran.append("hotel") or {"status": "ok", "tool": "search_hotels", "hotels": []},
        },
    )
    result = graph.invoke(
        {"user_input": "先查机票", "session_id": "follow", "user_context": {}},
        config={"configurable": {"thread_id": "react-follow"}},
    )
    assert ran == ["北京", "hotel"]
    assert client.calls == 3
    assert result["result_store"]["this_turn"]["tools"] == ["search_flights", "search_hotels"]


def test_second_batch_does_not_mutate_the_previous_call_list(monkeypatch):
    from smartflight.agent.agent import tools_node

    existing = [{"id": "old", "tool": "search_flights"}]

    def fake(calls, state):
        return [{"status": "ok", "tool": "search_hotels", "hotels": [{"name": "A"}]}]

    monkeypatch.setattr("smartflight.agent.agent.execute_tool_calls", fake)
    result = tools_node(
        {
            "messages": [
                {
                    "role": "assistant",
                    "pending_tool_calls": [
                        {"id": "h", "name": "search_hotels", "arguments": {}}
                    ],
                }
            ],
            "result_store": {"this_turn": {"calls": existing, "tools": ["search_flights"]}},
            "tool_rounds": 1,
        }
    )
    assert existing == [{"id": "old", "tool": "search_flights"}]
    assert [item["id"] for item in result["result_store"]["this_turn"]["calls"]] == ["old", "h"]


def test_slim_tool_view_keeps_identity_order_and_business_fields():
    from smartflight.agent.react_tools import model_tool_view

    view = model_tool_view(
        {
            "status": "ok",
            "tool": "search_flights",
            "html": "<html>secret</html>",
            "evidence": {"raw": "x" * 5000},
            "flights": [
                {
                    "id": "quote-1",
                    "from_airport": "PEK",
                    "to_airport": "CTU",
                    "departure_date": "2026-12-15",
                    "airlines": ["MU"],
                    "price": 880,
                    "currency": "CNY",
                    "flights": [{"flight_number": "MU1234"}],
                    "evidence": {"html": "<div>"},
                },
                {"id": "quote-2", "from_airport": "PEK", "to_airport": "CTU", "price": 960},
            ],
        }
    )
    assert "html" not in view and "evidence" not in view
    assert [item["index"] for item in view["flights"]] == [1, 2]
    assert view["flights"][0]["id"] == "quote-1"
    assert view["flights"][0]["from_airport"] == "PEK"
    assert view["flights"][0]["price"] == 880
    assert "flights" not in view["flights"][0]
    assert "evidence" not in view["flights"][0]


def test_fact_only_change_is_inherited_and_a_hypothetical_is_not(monkeypatch):
    from smartflight.agent.react_tools import _fill

    seen = []

    def flights(args, state):
        seen.append(state["trip_context"].get("origin"))
        return {"status": "ok", "tool": "search_flights", "flights": [], "requires_follow_up": False}

    _install(
        monkeypatch,
        [
            {
                "tool_calls": [
                    _tool("record_trip", {"origin": "上海", "update_trip": True}, "r1"),
                ]
            },
            {"content": "出发地已改为上海，还没有查询。", "tools": False},
            {
                "tool_calls": [
                    _tool(
                        "search_flights",
                        {"destination": "成都", "departure_date": "2026-12-15"},
                        "f1",
                    )
                ]
            },
            {"content": "按上海出发查了。", "tools": False},
            {
                "tool_calls": [
                    _tool("record_trip", {"origin": "广州"}, "r2"),
                ]
            },
            {"content": "这只是假设，没有改行程。", "tools": False},
        ],
        {"search_flights": flights},
    )
    saved = graph.invoke(
        {
            "user_input": "出发地改成上海，先别查",
            "session_id": "facts",
            "user_context": {},
            "trip_context": {"origin": "北京", "destination": "成都"},
        },
        config={"configurable": {"thread_id": "react-facts"}},
    )
    assert saved["trip_context"]["origin"] == "上海"
    assert saved["result_store"]["this_turn"]["tools"] == ["record_trip"]
    searched = graph.invoke(
        {"user_input": "现在查机票", "session_id": "facts", "user_context": {}},
        config={"configurable": {"thread_id": "react-facts"}},
    )
    assert seen == ["上海"]
    filled = _fill(
        {"destination": "成都", "departure_date": "2026-12-15"},
        searched["trip_context"],
        "origin",
        "destination",
        "departure_date",
    )
    assert filled["origin"] == "上海"
    hypothetical = graph.invoke(
        {"user_input": "如果改从广州出发呢", "session_id": "facts", "user_context": {}},
        config={"configurable": {"thread_id": "react-facts"}},
    )
    assert hypothetical["trip_context"]["origin"] == "上海"
