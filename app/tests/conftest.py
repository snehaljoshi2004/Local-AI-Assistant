"""Shared test setup: a fake Ollama server, the real MCP server, and the web app's test client.

The fake answers like Ollama's HTTP API, so the tests never need Ollama, a GPU
or the internet. Run all tests from the project folder with:

    python -m pytest app/tests
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(APP_DIR), str(APP_DIR / "benchmarks")]

import ollama_client  # noqa: E402  (needs the path above)


def reply(text="", thinking="", tool_calls=None, done_reason="stop", eval_count=20, eval_ns=250_000_000):
    """One streamed chat answer in Ollama's format: pieces of thinking and text,
    optional tool calls, and a last message with Ollama's counters."""
    events = [{"message": {"role": "assistant", "content": "", "thinking": thinking[i:i + 5]}}
              for i in range(0, len(thinking), 5)]
    events += [{"message": {"role": "assistant", "content": text[i:i + 5]}} for i in range(0, len(text), 5)]
    if tool_calls:
        events.append({"message": {"role": "assistant", "content": "",
                                   "tool_calls": [{"function": {"name": n, "arguments": a}} for n, a in tool_calls]}})
    events.append({"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": done_reason,
                   "eval_count": eval_count, "eval_duration": eval_ns, "prompt_eval_count": 12,
                   "prompt_eval_duration": 10_000_000, "load_duration": 1_000_000})
    return events


def groq_reply(text="", reasoning="", tool_calls=None, finish="stop", completion_tokens=30, completion_time=0.2):
    """One streamed Groq answer, OpenAI style: content and reasoning pieces, tool calls
    split into fragments (name first, then the arguments in parts), usage at the end."""
    chunks = [{"choices": [{"index": 0, "delta": {"reasoning": reasoning[i:i + 5]}}]} for i in range(0, len(reasoning), 5)]
    chunks += [{"choices": [{"index": 0, "delta": {"content": text[i:i + 5]}}]} for i in range(0, len(text), 5)]
    for n, (name, arguments) in enumerate(tool_calls or []):
        args = json.dumps(arguments)
        chunks.append({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": n, "id": f"call_{name}_{n}", "type": "function", "function": {"name": name, "arguments": ""}}]}}]})
        for i in range(0, len(args), 7):
            chunks.append({"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": n, "function": {"arguments": args[i:i + 7]}}]}}]})
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if tool_calls else finish}]})
    chunks.append({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": completion_tokens,
                                            "completion_time": completion_time, "prompt_time": 0.01}})
    return chunks


class FakeOllama:
    """Scriptable stand-in for Ollama. Queue answers with .replies.append(reply(...));
    without one, chat answers "Hello there". Every request is kept in .requests."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.models = {"qwen3.5:4b": ["completion", "tools", "thinking"],
                       "llama3.2:3b": ["completion", "tools"],
                       "plain:latest": ["completion"]}
        self.requests = []
        self.replies = []
        self.loaded = set()
        self.groq_replies = []   # answers for the Groq mode (see groq_reply)
        self.groq_headers = []

    def chats(self):
        """Chat requests that asked something (not model loads)."""
        return [b for p, b in self.requests if p == "/api/chat" and b.get("messages")]


def make_handler(fake):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, events):
            data = "\n".join(json.dumps(e) for e in events).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/api/tags":
                return self.send(200, [{"models": [{"name": n} for n in fake.models]}])
            if self.path == "/api/ps":
                return self.send(200, [{"models": [{"name": n, "model": n, "size": 3 << 30, "size_vram": 2 << 30}
                                                   for n in fake.loaded]}])
            if self.path == "/api/version":
                return self.send(200, [{"version": "0.40.25"}])
            self.send(404, [{"error": "not found"}])

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.requests.append((self.path, body))
            if self.path == "/chat/completions":  # Groq
                fake.groq_headers.append(dict(self.headers))
                chunks = fake.groq_replies.pop(0) if fake.groq_replies else groq_reply("Hello from Groq")
                if isinstance(chunks, tuple):  # (status, error message)
                    return self.send(chunks[0], [{"error": {"message": chunks[1], "type": "error"}}])
                data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data.encode())))
                self.end_headers()
                self.wfile.write(data.encode())
                return
            model = body.get("model")
            if model not in fake.models:
                return self.send(404, [{"error": f"model '{model}' not found"}])
            if self.path == "/api/show":
                return self.send(200, [{"capabilities": fake.models[model]}])
            if "think" in body and "thinking" not in fake.models[model]:
                return self.send(400, [{"error": f"\"{model}\" does not support thinking"}])
            if body.get("keep_alive") == 0:
                fake.loaded.discard(model)
                return self.send(200, [{"done": True, "done_reason": "unload"}])
            fake.loaded.add(model)
            if self.path == "/api/chat" and not body.get("messages"):
                return self.send(200, [{"done": True, "done_reason": "load"}])
            if self.path == "/api/generate":
                return self.send(200, [{"response": "Hi", "done": True, "eval_count": 2, "eval_duration": 10**8}])
            events = fake.replies.pop(0) if fake.replies else reply("Hello there")
            if isinstance(events, bytes):  # raw bytes, then the connection is cut (a crash mid-answer)
                self.send_response(200)
                self.send_header("Content-Length", str(len(events) + 1000))
                self.end_headers()
                self.wfile.write(events)
                self.wfile.flush()
                self.close_connection = True
                return
            if isinstance(events, tuple):  # (status, error message)
                return self.send(events[0], [{"error": events[1]}])
            if body.get("stream") is False:
                text = "".join(e.get("message", {}).get("content", "") for e in events)
                return self.send(200, [{"message": {"role": "assistant", "content": text}, "done": True}])
            self.send(200, events)
    return Handler


@pytest.fixture(scope="session")
def _fake_server():
    fake = FakeOllama()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(fake))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield fake
    server.shutdown()


@pytest.fixture
def fake_ollama(_fake_server, monkeypatch):
    """A fresh fake Ollama for each test; all app code talks to it."""
    _fake_server.reset()
    monkeypatch.setattr(ollama_client, "OLLAMA_URL", _fake_server.url)
    monkeypatch.setattr(ollama_client, "GROQ_API_KEY", "")   # Ollama mode, even if a key is set in the shell
    monkeypatch.delenv("DEFAULT_MODEL", raising=False)
    return _fake_server


@pytest.fixture
def fake_groq(fake_ollama, monkeypatch):
    """The hosted mode: the app talks to a fake Groq (on the same test server)."""
    monkeypatch.setattr(ollama_client, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(ollama_client, "GROQ_URL", fake_ollama.url)
    monkeypatch.setattr(ollama_client, "GROQ_MODELS", ["openai/gpt-oss-20b"])
    return fake_ollama


@pytest.fixture(scope="session")
def toolbox():
    """The real MCP server (app/mcp_server.py), started once for all tests."""
    from agent import ToolBox
    with ToolBox() as tools:
        yield tools


@pytest.fixture
def web(fake_ollama, toolbox, monkeypatch):
    """Flask test client for the web chat, using the fake Ollama and the shared MCP server."""
    import web_ui
    monkeypatch.setattr(web_ui, "_capabilities", {})
    monkeypatch.setattr(web_ui, "_toolbox", toolbox)
    return web_ui.app.test_client()


def stream_events(response):
    """The JSON events of a /chat response."""
    return [json.loads(line[6:]) for line in response.get_data(as_text=True).split("\n\n")
            if line.startswith("data: ")]
