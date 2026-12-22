"""Talking to Ollama: requests, streaming, timing and errors."""

import pytest

import ollama_client as ollama
from conftest import reply


def test_list_models(fake_ollama):
    assert ollama.list_models() == ["qwen3.5:4b", "llama3.2:3b", "plain:latest"]


def test_ollama_not_running(monkeypatch):
    monkeypatch.setattr(ollama, "OLLAMA_URL", "http://127.0.0.1:9")
    with pytest.raises(ollama.OllamaError, match="Cannot reach Ollama"):
        ollama.list_models()
    with pytest.raises(ollama.OllamaError, match="Cannot reach Ollama"):
        ollama.generate("llama3.2:3b", "Hi")


def test_missing_model_message(fake_ollama):
    with pytest.raises(ollama.OllamaError, match="model 'nope' not found"):
        list(ollama.Stream("nope", messages=[{"role": "user", "content": "Hi"}]))


def test_stream_text_and_stats(fake_ollama):
    fake_ollama.replies.append(reply("Hello world", eval_count=40, eval_ns=500_000_000))
    stream = ollama.Stream("llama3.2:3b", messages=[{"role": "user", "content": "Hi"}])
    assert "".join(stream) == "Hello world"
    # speed comes from Ollama's own counters: 40 tokens in 0.5 s
    assert stream.stats["tokens_per_second"] == 80.0
    assert stream.stats["tokens_generated"] == 40
    assert stream.stats["done_reason"] == "stop"
    assert stream.stats["time_to_first_token_ms"] >= 0


def test_stream_events_thinking_and_tool_calls(fake_ollama):
    fake_ollama.replies.append(reply("Done", thinking="Let me think", tool_calls=[("calculate", {"expression": "1+1"})]))
    events = list(ollama.Stream("qwen3.5:4b", messages=[{"role": "user", "content": "Hi"}], think=True).events())
    kinds = [k for k, _ in events]
    assert "".join(v for k, v in events if k == "thinking") == "Let me think"
    assert "".join(v for k, v in events if k == "text") == "Done"
    assert ("tool_calls", [{"function": {"name": "calculate", "arguments": {"expression": "1+1"}}}]) in events
    assert kinds.index("thinking") < kinds.index("text")


def test_error_in_the_middle_of_a_stream(fake_ollama):
    fake_ollama.replies.append([{"message": {"content": "Hel"}}, {"error": "out of memory"}])
    with pytest.raises(ollama.OllamaError, match="out of memory"):
        list(ollama.Stream("llama3.2:3b", messages=[{"role": "user", "content": "Hi"}]))


def test_connection_lost_during_the_answer(fake_ollama):
    fake_ollama.replies.append(b'{"message": {"content": "Hel"}}\n')
    with pytest.raises(ollama.OllamaError, match="connection to Ollama was lost"):
        list(ollama.Stream("llama3.2:3b", messages=[{"role": "user", "content": "Hi"}]))


def test_garbled_reply(fake_ollama):
    fake_ollama.replies.append([{"message": {"content": "ok"}}, "not json"])
    with pytest.raises(ollama.OllamaError, match="could not be read"):
        list(ollama.Stream("llama3.2:3b", messages=[{"role": "user", "content": "Hi"}]))


def test_request_contents(fake_ollama):
    list(ollama.Stream("qwen3.5:4b", messages=[{"role": "user", "content": "Hi"}], options={"temperature": 0},
                       think=False, tools=[{"type": "function"}], format={"type": "object"}))
    body = fake_ollama.chats()[-1]
    assert body["options"] == {"temperature": 0}
    assert body["think"] is False and body["tools"] == [{"type": "function"}] and body["format"] == {"type": "object"}
    list(ollama.Stream("llama3.2:3b", messages=[{"role": "user", "content": "Hi"}]))
    body = fake_ollama.chats()[-1]
    # only thinking models accept "think", so it is left out when None
    assert "think" not in body and "tools" not in body and "format" not in body


def test_generate(fake_ollama):
    assert ollama.generate("llama3.2:3b", "Hello?", {"temperature": 0}) == "Hi"
    path, body = fake_ollama.requests[-1]
    assert path == "/api/generate" and body["prompt"] == "Hello?" and body["stream"] is False


@pytest.mark.parametrize("installed, env, expected", [
    (["llama3.2:3b", "qwen3.5:4b"], None, "qwen3.5:4b"),        # preferred model first
    (["mistral:latest", "llama3.2:3b"], None, "llama3.2:3b"),
    (["mistral:latest"], None, "mistral:latest"),               # else the first installed
    (["mistral:latest", "qwen3.5:4b"], "mistral:latest", "mistral:latest"),
    (["qwen3.5:4b"], "not-installed", "qwen3.5:4b"),            # DEFAULT_MODEL ignored if missing
    ([], None, None),
])
def test_pick_default_model(monkeypatch, installed, env, expected):
    if env:
        monkeypatch.setenv("DEFAULT_MODEL", env)
    else:
        monkeypatch.delenv("DEFAULT_MODEL", raising=False)
    assert ollama.pick_default_model(installed) == expected


def test_load_and_memory(fake_ollama):
    assert ollama.model_memory_mb("plain") == (None, None)       # not loaded
    ollama.load_model("plain:latest", {"num_ctx": 8192})
    assert fake_ollama.requests[-1][1]["options"] == {"num_ctx": 8192}
    assert ollama.model_memory_mb("plain") == (3072, 2048)       # "plain" means plain:latest
    assert ollama.loaded_models() == ["plain:latest"]
    ollama.unload_model("plain:latest")
    assert ollama.loaded_models() == []


def test_capabilities_and_version(fake_ollama):
    assert "thinking" in ollama.model_capabilities("qwen3.5:4b")
    assert ollama.version() == "0.40.25"



def test_default_address_is_127_0_0_1():
    # "localhost" made every request wait about 2 s on Windows (IPv6 tried first).
    # Checked in a fresh Python so the module used by the other tests is left alone.
    import os
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items() if k != "OLLAMA_URL"}
    out = subprocess.run([sys.executable, "-c", "import ollama_client; print(ollama_client.OLLAMA_URL)"],
                         cwd=ollama.__file__.rsplit(os.sep, 1)[0], env=env, capture_output=True, text=True)
    assert out.stdout.strip() == "http://127.0.0.1:11434"
