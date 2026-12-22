"""The hosted mode: the same app, with answers from Groq instead of Ollama."""

import json

import pytest

import ollama_client as ollama
import web_ui
from agent import run_agent
from conftest import groq_reply, stream_events

ASK = [{"role": "user", "content": "Hi"}]


def test_models_and_capabilities(fake_groq):
    assert ollama.using_groq() and ollama.backend_label() == "Groq (hosted demo)"
    assert ollama.list_models() == ["openai/gpt-oss-20b"]
    assert ollama.model_capabilities("openai/gpt-oss-20b") == ["completion", "tools", "thinking"]
    with pytest.raises(ollama.OllamaError, match="not offered"):
        ollama.model_capabilities("llama3.2:3b")
    # nothing to load, unload or measure on Groq, and no request is made for it
    assert ollama.load_model("openai/gpt-oss-20b") == 0.0
    ollama.unload_model("openai/gpt-oss-20b")
    assert ollama.model_memory_mb("openai/gpt-oss-20b") == (None, None) and ollama.loaded_models() == []
    assert fake_groq.requests == []


def test_stream_text_reasoning_and_stats(fake_groq):
    fake_groq.groq_replies.append(groq_reply("Hello there", reasoning="Short greeting.", completion_tokens=50, completion_time=0.25))
    stream = ollama.Stream("openai/gpt-oss-20b", messages=ASK, options={"temperature": 0.3, "num_predict": 300}, think=True)
    events = list(stream.events())
    assert "".join(v for k, v in events if k == "text") == "Hello there"
    assert "".join(v for k, v in events if k == "thinking") == "Short greeting."
    assert stream.stats["tokens_per_second"] == 200.0 and stream.stats["tokens_generated"] == 50
    path, body = fake_groq.requests[-1]
    assert path == "/chat/completions" and fake_groq.groq_headers[-1]["Authorization"] == "Bearer test-key"
    assert body["temperature"] == 0.3 and body["stream"] is True
    # gpt-oss reasons before answering, so its reasoning gets room on top of the answer's limit
    assert body["max_completion_tokens"] == 300 + ollama.GROQ_REASONING_BUDGET
    assert body["reasoning_format"] == "parsed" and body["reasoning_effort"] == "medium"
    assert "num_ctx" not in json.dumps(body)


def test_reasoning_hidden_when_thinking_is_off(fake_groq):
    list(ollama.Stream("openai/gpt-oss-20b", messages=ASK, think=False))
    body = fake_groq.requests[-1][1]
    assert body["reasoning_format"] == "hidden" and body["reasoning_effort"] == "low"


def test_tool_calls_in_fragments_are_put_together(fake_groq):
    fake_groq.groq_replies.append(groq_reply(tool_calls=[("calculate", {"expression": "2450 * 0.18"}),
                                                         ("get_current_time", {"timezone": "Asia/Tokyo"})]))
    events = list(ollama.Stream("openai/gpt-oss-20b", messages=ASK, tools=[{"type": "function"}]).events())
    assert ("tool_calls", [
        {"id": "call_calculate_0", "function": {"name": "calculate", "arguments": {"expression": "2450 * 0.18"}}},
        {"id": "call_get_current_time_1", "function": {"name": "get_current_time", "arguments": {"timezone": "Asia/Tokyo"}}},
    ]) in events
    assert fake_groq.requests[-1][1]["tools"] == [{"type": "function"}]


def test_messages_are_converted_for_groq():
    history = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": "", "thinking": "use tools",
         "tool_calls": [{"id": "abc", "function": {"name": "get_weather", "arguments": {"city": "Pune"}}},
                        {"function": {"name": "get_current_time", "arguments": {}}}]},
        {"role": "tool", "tool_name": "get_weather", "content": "{\"temperature_c\": 24}"},
        {"role": "tool", "tool_name": "get_current_time", "content": "{\"time\": \"10:00\"}"},
    ]
    converted = ollama.to_openai_messages(history)
    calls = converted[2]["tool_calls"]
    assert calls[0] == {"id": "abc", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Pune"}'}}
    assert calls[1]["id"]                                       # a call without an id gets one
    assert [m.get("tool_call_id") for m in converted[3:]] == ["abc", calls[1]["id"]]   # results answer their calls
    assert "thinking" not in converted[2] and converted[2]["content"] is None


def test_structured_output(fake_groq):
    list(ollama.Stream("openai/gpt-oss-20b", messages=ASK, format={"type": "object"}))
    assert fake_groq.requests[-1][1]["response_format"] == {
        "type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "object"}}}


def test_answer_cut_by_the_limit(fake_groq):
    fake_groq.groq_replies.append(groq_reply("Partial", finish="length"))
    stream = ollama.Stream("openai/gpt-oss-20b", messages=ASK)
    list(stream)
    assert stream.stats["done_reason"] == "length"


def test_free_limit_reached(fake_groq):
    fake_groq.groq_replies.append((429, "Rate limit reached"))
    with pytest.raises(ollama.OllamaError, match="free Groq limit"):
        list(ollama.Stream("openai/gpt-oss-20b", messages=ASK))


def test_groq_error_message(fake_groq):
    fake_groq.groq_replies.append((400, "max_completion_tokens is too large"))
    with pytest.raises(ollama.OllamaError, match="Groq error \\(400\\): max_completion_tokens is too large"):
        list(ollama.Stream("openai/gpt-oss-20b", messages=ASK))


def test_error_inside_the_stream(fake_groq):
    fake_groq.groq_replies.append([{"choices": [{"index": 0, "delta": {"content": "Hel"}}]},
                                   {"error": {"message": "service unavailable"}}])
    with pytest.raises(ollama.OllamaError, match="service unavailable"):
        list(ollama.Stream("openai/gpt-oss-20b", messages=ASK))


def test_agent_with_groq(fake_groq, toolbox):
    fake_groq.groq_replies += [groq_reply(tool_calls=[("calculate", {"expression": "17.5 / 100 * 3280"})]),
                               groq_reply("It is 574.")]
    events = list(run_agent("openai/gpt-oss-20b", [{"role": "user", "content": "17.5% of 3280?"}], toolbox))
    assert ("tool_result", {"name": "calculate", "result": "574", "is_error": False}) in events
    second = fake_groq.requests[-1][1]["messages"]
    # the result goes back as a "tool" message that names the call it answers
    assert second[-2]["tool_calls"][0]["id"] == "call_calculate_0"
    assert second[-1] == {"role": "tool", "tool_call_id": "call_calculate_0", "content": "574"}


def test_web_chat_on_groq(fake_groq, toolbox, monkeypatch):
    monkeypatch.setattr(web_ui, "_capabilities", {})
    monkeypatch.setattr(web_ui, "_toolbox", toolbox)
    web = web_ui.app.test_client()
    html = web.get("/").get_data(as_text=True)
    assert "Groq (hosted demo)" in html and 'value="openai/gpt-oss-20b" selected' in html
    assert "test-key" not in html                                # the API key never reaches the browser
    assert web.get("/health").json == {"status": "ok", "backend": "Groq (hosted demo)"}
    assert web.post("/load", json={"model": "openai/gpt-oss-20b"}).json == {
        "seconds": 0.0, "can_think": True, "can_use_tools": True}
    fake_groq.groq_replies.append(groq_reply("Hi from the demo"))
    events = stream_events(web.post("/chat", json={"model": "openai/gpt-oss-20b", "messages": ASK}))
    assert "".join(e["text"] for e in events if e["type"] == "text") == "Hi from the demo"
    assert events[-1]["type"] == "done"
