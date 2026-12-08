from smartflight.agent.agent import _sanitize_history_for_llm
from smartflight.services.privacy import REDACTED, scrub_user_text


def test_scrub_password_and_id():
    text = "我的身份证号是110101199001011234、银行卡密码是654321，帮我买去成都的机票。"
    out, changed = scrub_user_text(text)
    assert changed
    assert "654321" not in out
    assert "110101199001011234" not in out
    assert REDACTED in out
    assert "成都" in out


def test_sanitize_drops_orphan_tools():
    messages = [
        {"role": "user", "content": "查机票"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_flights", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"status":"ok","flights":[{"id":"F1","price":100}],"flights_count":1}'},
        {"role": "assistant", "content": "这是结果"},
        {"role": "user", "content": "再查酒店"},
        {"role": "tool", "tool_call_id": "orphan", "content": '{"status":"ok"}'},
    ]
    fixed = _sanitize_history_for_llm(messages, max_messages=10)
    assert all(not (m.get("role") == "tool" and m.get("tool_call_id") == "orphan") for m in fixed)
    assert any(m.get("role") == "user" and "酒店" in m.get("content", "") for m in fixed)


def test_sanitize_compacts_old_tools():
    old = {"status": "ok", "flights": [{"id": "F1", "price": 9, "summary": "x" * 200}], "flights_count": 1}
    messages = []
    for i in range(6):
        cid = f"c{i}"
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": cid, "type": "function", "function": {"name": "search_flights", "arguments": "{}"}}],
            }
        )
        messages.append({"role": "tool", "tool_call_id": cid, "content": __import__("json").dumps(old)})
        messages.append({"role": "user", "content": f"继续{i}"})
    fixed = _sanitize_history_for_llm(messages, max_messages=40)
    tool_bodies = [m["content"] for m in fixed if m.get("role") == "tool"]
    assert tool_bodies
    assert any("flight_ids" in b or "flights_count" in b for b in tool_bodies)
