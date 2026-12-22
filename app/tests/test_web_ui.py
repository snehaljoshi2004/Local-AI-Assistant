"""The web chat's server: pages, input checks, streaming, tools and benchmark."""

import pytest

import web_ui
from conftest import reply, stream_events

ASK = {"model": "llama3.2:3b", "messages": [{"role": "user", "content": "Hi"}]}


def test_page_starts_on_the_preferred_model(web):
    html = web.get("/").get_data(as_text=True)
    assert 'value="qwen3.5:4b" selected' in html
    assert "Ollama at 127.0.0.1:" in html


def test_page_without_models(web, fake_ollama):
    fake_ollama.models = {}
    assert "No models installed" in web.get("/").get_data(as_text=True)


def test_page_without_ollama(web, monkeypatch):
    monkeypatch.setattr(web_ui.ollama, "OLLAMA_URL", "http://127.0.0.1:9")
    assert "Cannot reach Ollama" in web.get("/").get_data(as_text=True)


@pytest.mark.parametrize("body, message", [
    ([1, 2], "JSON object"),
    ({"messages": ASK["messages"]}, "Choose a model"),
    ({"model": "llama3.2:3b"}, "No messages"),
    ({**ASK, "messages": [{"role": "system", "content": "x"}]}, "role"),
    ({**ASK, "messages": [{"role": "user", "content": 5}]}, "role"),
    ({**ASK, "messages": [{"role": "assistant", "content": "hi"}]}, "last message"),
    ({**ASK, "messages": [{"role": "user", "content": "   "}]}, "last message"),
    ({**ASK, "messages": [{"role": "user", "content": "x" * 8001}]}, "8000"),
    ({**ASK, "temperature": "hot"}, "temperature must be a number"),
    ({**ASK, "temperature": True}, "temperature must be a number"),
    ({**ASK, "temperature": 3}, "between"),
    ({**ASK, "max_tokens": 99999}, "between"),
    ({**ASK, "think": "yes"}, "true or false"),
    ({**ASK, "tools": 1}, "true or false"),
])
def test_bad_requests_get_a_clear_400(web, body, message):
    response = web.post("/chat", json=body)
    assert response.status_code == 400
    assert message in response.json["error"]


def test_not_json(web):
    assert web.post("/chat", data="junk", content_type="application/json").status_code == 400


def test_chat_streams_text_then_stats(web, fake_ollama):
    fake_ollama.replies.append(reply("class User:\n    pass\n=====", eval_count=30, eval_ns=300_000_000))
    events = stream_events(web.post("/chat", json={**ASK, "temperature": 0.3, "max_tokens": 200}))
    assert "".join(e["text"] for e in events if e["type"] == "text") == "class User:\n    pass\n====="
    assert events[-1]["type"] == "done" and events[-1]["stats"]["tokens_per_second"] == 100.0
    sent = fake_ollama.chats()[0]
    assert sent["options"] == {"temperature": 0.3, "num_predict": 200}
    assert "think" not in sent and "tools" not in sent


def test_only_recent_messages_are_sent(web, fake_ollama):
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(15)]
    stream_events(web.post("/chat", json={**ASK, "messages": history}))
    sent = fake_ollama.chats()[0]["messages"]
    assert len(sent) == web_ui.CONTEXT_MESSAGES and sent[-1]["content"] == "m14"


def test_server_keeps_no_conversation(web, fake_ollama):
    # what the model sees is exactly what this browser tab sent: nothing from other tabs
    stream_events(web.post("/chat", json={**ASK, "messages": [{"role": "user", "content": "My name is Snehal"}]}))
    stream_events(web.post("/chat", json={**ASK, "messages": [{"role": "user", "content": "What is my name?"}]}))
    assert fake_ollama.chats()[1]["messages"] == [{"role": "user", "content": "What is my name?"}]


def test_think_only_for_thinking_models(web, fake_ollama):
    fake_ollama.replies.append(reply("Hi", thinking="Hmm"))
    events = stream_events(web.post("/chat", json={**ASK, "model": "qwen3.5:4b", "think": True}))
    assert fake_ollama.chats()[0]["think"] is True
    assert [e["text"] for e in events if e["type"] == "thinking"] == ["Hmm"]
    # a model that cannot think never gets the option (Ollama would refuse it)
    events = stream_events(web.post("/chat", json={**ASK, "think": True}))
    assert "think" not in fake_ollama.chats()[1] and events[-1]["type"] == "done"


def test_chat_with_tools(web, fake_ollama):
    fake_ollama.replies += [reply(tool_calls=[("calculate", {"expression": "2450 * 0.18"})]), reply("It is 441.")]
    events = stream_events(web.post("/chat", json={**ASK, "tools": True}))
    assert {"type": "tool_call", "name": "calculate", "arguments": {"expression": "2450 * 0.18"}} in events
    assert {"type": "tool_result", "name": "calculate", "result": "441", "is_error": False} in events
    assert events[-1]["type"] == "done"


def test_tools_ignored_for_models_without_them(web, fake_ollama):
    stream_events(web.post("/chat", json={**ASK, "model": "plain:latest", "tools": True}))
    assert "tools" not in fake_ollama.chats()[0]


def test_ollama_errors_arrive_as_an_event(web):
    events = stream_events(web.post("/chat", json={**ASK, "model": "missing"}))
    assert events == [{"type": "error", "message": "Ollama error (404): model 'missing' not found"}]


def test_load_reports_capabilities(web):
    assert web.post("/load", json={"model": "qwen3.5:4b"}).json | {"seconds": 0} == {
        "seconds": 0, "can_think": True, "can_use_tools": True}
    assert web.post("/load", json={"model": "plain:latest"}).json["can_use_tools"] is False
    assert web.post("/load", json={"model": "missing"}).status_code == 502


def test_benchmark_loads_the_model_first(web, fake_ollama):
    result = web.post("/benchmark", json={"model": "llama3.2:3b"}).json
    paths = [(p, bool(b.get("messages"))) for p, b in fake_ollama.requests if p == "/api/chat"]
    assert paths == [("/api/chat", False), ("/api/chat", True)]   # load, then the test question
    assert result["tokens_per_second"] == 80.0 and "load_seconds" in result
