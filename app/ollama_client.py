"""One place for talking to the model, so every script uses the same address,
error handling and timing.

Locally that is Ollama. For the hosted demo (a free server cannot run Ollama),
set GROQ_API_KEY and every request goes to Groq's API instead; the rest of the
app works the same way."""

import json
import os
import time

import requests

# 127.0.0.1 rather than "localhost": on Windows, "localhost" is tried over IPv6
# first and every request waits about 2 seconds before falling back to IPv4
# (measured on the RTX 4050 laptop: 2.1 s for localhost, 0.01 s for 127.0.0.1).
# Set OLLAMA_URL to use another address, e.g. http://host.docker.internal:11434
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")

# Context window (prompt + answer, in tokens) for every request. Ollama's default
# of 4096 silently drops the start of long chats and is too small for thinking.
CONTEXT_WINDOW = 8192

# Hosted demo: with GROQ_API_KEY set, requests go to Groq instead of Ollama
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_URL = os.environ.get("GROQ_URL", "https://api.groq.com/openai/v1").rstrip("/")
GROQ_MODELS = [m.strip() for m in os.environ.get("GROQ_MODELS", "openai/gpt-oss-20b").split(",") if m.strip()]
# gpt-oss always reasons before answering; these tokens are added on top of the
# answer's limit so the reasoning cannot use up the whole answer
GROQ_REASONING_BUDGET = 2048

# Models to start with, best first, if installed (see pick_default_model)
PREFERRED_MODELS = ["qwen3.5:4b", "llama3.2:3b"]

# Seconds to wait for Ollama. Loading a 7B model for the first time can be slow.
TIMEOUT = 300


class OllamaError(Exception):
    """The model server (Ollama, or Groq when hosted) is unreachable, the model is
    missing, or the server returned an error."""


def using_groq():
    return bool(GROQ_API_KEY)


def backend_label():
    """Where answers come from, for the web page."""
    return "Groq (hosted demo)" if using_groq() else "Ollama at " + OLLAMA_URL.split("://")[-1]


def _post(path, payload, stream=False):
    if using_groq():
        url, name = f"{GROQ_URL}{path}", "Groq"
        headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
    else:
        url, name, headers = f"{OLLAMA_URL}{path}", "Ollama", None
    try:
        response = requests.post(url, json=payload, headers=headers, stream=stream, timeout=TIMEOUT)
    except requests.ConnectionError:
        where = "Groq" if using_groq() else f"Ollama at {OLLAMA_URL}. Is Ollama running?"
        raise OllamaError(f"Cannot reach {where}") from None
    except requests.Timeout:
        raise OllamaError(f"{name} did not answer within {TIMEOUT} seconds.") from None
    if response.status_code != 200:
        if using_groq() and response.status_code == 429:
            raise OllamaError("The hosted demo has reached its free Groq limit. Please try again in a minute.")
        try:
            message = response.json().get("error", response.text)
            if isinstance(message, dict):  # Groq: {"error": {"message": ...}}
                message = message.get("message", message)
        except ValueError:
            message = response.text
        raise OllamaError(f"{name} error ({response.status_code}): {message}")
    return response


def list_models():
    """Names of the models installed in Ollama (or offered on Groq)."""
    if using_groq():
        return list(GROQ_MODELS)
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        response.raise_for_status()
    except requests.ConnectionError:
        raise OllamaError(f"Cannot reach Ollama at {OLLAMA_URL}. Is Ollama running?") from None
    except requests.RequestException as e:
        raise OllamaError(f"Cannot list models from Ollama at {OLLAMA_URL}: {e}") from None
    return [m["name"] for m in response.json().get("models", [])]


def model_memory_mb(model):
    """Memory the loaded model uses, from Ollama itself: (total MB, MB on the GPU).
    Returns (None, None) if the model is not loaded (or runs on Groq)."""
    if using_groq():
        return None, None
    try:
        response = requests.get(f"{OLLAMA_URL}/api/ps", timeout=10)
        response.raise_for_status()
    except requests.RequestException:
        return None, None
    if ":" not in model:
        model += ":latest"  # Ollama lists "mistral" as "mistral:latest"
    for m in response.json().get("models", []):
        if m.get("name") == model or m.get("model") == model:
            return round(m.get("size", 0) / 2**20), round(m.get("size_vram", 0) / 2**20)
    return None, None


def model_capabilities(model):
    """What a model can do, from Ollama: e.g. ["completion", "tools", "thinking"]."""
    if using_groq():
        if model not in GROQ_MODELS:
            raise OllamaError(f"Groq error (404): model '{model}' is not offered here")
        # gpt-oss can show its reasoning, which the app treats like thinking
        return ["completion", "tools"] + (["thinking"] if "gpt-oss" in model else [])
    return _post("/api/show", {"model": model}).json().get("capabilities", [])


def pick_default_model(installed):
    """The model to start with: DEFAULT_MODEL if set and installed, else the
    first installed model from PREFERRED_MODELS, else the first installed one."""
    wanted = os.environ.get("DEFAULT_MODEL")
    for name in ([wanted] if wanted else []) + PREFERRED_MODELS:
        if name in installed:
            return name
    return installed[0] if installed else None


def load_model(model, options=None):
    """Load a model into memory without asking it anything.
    Pass the same options (e.g. num_ctx) that later requests use, or Ollama
    reloads the model for them. Returns the seconds it took (about 0 if loaded)."""
    if using_groq():
        return 0.0  # nothing to load: Groq's models are always ready
    start = time.perf_counter()
    _post("/api/chat", {"model": model, "messages": [], "stream": False, "options": options or {}})
    return round(time.perf_counter() - start, 2)


def loaded_models():
    """Names of the models Ollama has in memory right now."""
    if using_groq():
        return []
    try:
        response = requests.get(f"{OLLAMA_URL}/api/ps", timeout=10)
        response.raise_for_status()
    except requests.RequestException:
        return []
    return [m.get("name") or m.get("model") for m in response.json().get("models", [])]


def unload_model(model):
    """Free the memory a model uses (so the next model gets the whole GPU)."""
    if using_groq():
        return
    _post("/api/generate", {"model": model, "keep_alive": 0, "stream": False})


def version():
    """Ollama's version, e.g. "0.40.21"."""
    if using_groq():
        return "groq"
    try:
        return requests.get(f"{OLLAMA_URL}/api/version", timeout=10).json().get("version")
    except (requests.RequestException, ValueError):
        return None


class Stream:
    """Streams an answer piece by piece. Iterate over it to get the text;
    after the loop, .stats holds the timing.

        stream = Stream("llama3.2:3b", "Hi")
        for text in stream:
            print(text, end="")
        print(stream.stats["tokens_per_second"])

    Pass messages=[{"role": "user", "content": "Hi"}, ...] instead of a prompt
    to send a whole conversation (Ollama's chat API). For models that can think
    before answering, think=True or False turns that on or off; leave it None
    for models that can't, because only thinking models accept it.
    tools=[...] offers tools to the model (chat only); see app/agent.py.
    format={JSON schema} makes the model answer with JSON that fits the schema.
    Use .events() instead of iterating to also get the thinking text and tool calls.
    """

    def __init__(self, model, prompt=None, options=None, messages=None, think=None, tools=None, format=None):
        self.model = model
        self.prompt = prompt
        self.messages = messages
        self.options = options or {}
        self.think = think
        self.tools = tools
        self.format = format
        self.stats = None

    def __iter__(self):
        for kind, text in self.events():
            if kind == "text":
                yield text

    def events(self):
        """Yield ("thinking", text) and ("text", text) pieces as they arrive,
        and ("tool_calls", [...]) when the model asks to call tools."""
        if using_groq():
            yield from self._groq_events()
            return
        if self.messages is not None:
            path = "/api/chat"
            payload = {"model": self.model, "messages": self.messages}
        else:
            path = "/api/generate"
            payload = {"model": self.model, "prompt": self.prompt}
        payload.update({"stream": True, "options": self.options})
        if self.think is not None:
            payload["think"] = self.think
        if self.tools:
            payload["tools"] = self.tools
        if self.format is not None:
            payload["format"] = self.format
        start = time.perf_counter()
        first_token = None
        final = {}
        response = _post(path, payload, stream=True)
        with response:
            for data in _read_lines(response):
                if "error" in data:
                    raise OllamaError(f"Ollama error: {data['error']}")
                part = data.get("message", data)  # chat puts the text in "message"
                for kind, key in (("thinking", "thinking"), ("text", "content" if self.messages is not None else "response")):
                    text = part.get(key) or ""
                    if text:
                        if first_token is None:
                            first_token = time.perf_counter() - start
                        yield kind, text
                if part.get("tool_calls"):
                    yield "tool_calls", part["tool_calls"]
                if data.get("done"):
                    final = data
        self.stats = make_stats(final, first_token, time.perf_counter() - start)


    # ---------- Groq (OpenAI-style chat completions) ----------

    def _groq_events(self):
        messages = self.messages if self.messages is not None else [{"role": "user", "content": self.prompt}]
        payload = {"model": self.model, "messages": to_openai_messages(messages),
                   "stream": True, "stream_options": {"include_usage": True}}
        for ours, theirs in (("temperature", "temperature"), ("seed", "seed")):
            if ours in self.options:
                payload[theirs] = self.options[ours]
        reasoning = "gpt-oss" in self.model
        if "num_predict" in self.options:
            payload["max_completion_tokens"] = self.options["num_predict"] + (GROQ_REASONING_BUDGET if reasoning else 0)
        if reasoning:
            payload["reasoning_format"] = "parsed" if self.think else "hidden"
            payload["reasoning_effort"] = "medium" if self.think else "low"
        if self.tools:
            payload["tools"] = self.tools
        if self.format is not None:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": self.format}}

        start = time.perf_counter()
        first_token = None
        calls = {}            # tool calls arrive in pieces, keyed by their index
        finish, usage = None, {}
        response = _post("/chat/completions", payload, stream=True)
        with response:
            for chunk in _read_events(response):
                if "error" in chunk:
                    error = chunk["error"]
                    raise OllamaError(f"Groq error: {error.get('message', error) if isinstance(error, dict) else error}")
                usage = chunk.get("usage") or chunk.get("x_groq", {}).get("usage") or usage
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {})
                    for kind, key in (("thinking", "reasoning"), ("text", "content")):
                        text = delta.get(key) or ""
                        if text:
                            if first_token is None:
                                first_token = time.perf_counter() - start
                            yield kind, text
                    for piece in delta.get("tool_calls") or []:
                        call = calls.setdefault(piece.get("index", len(calls)), {"id": None, "name": "", "arguments": ""})
                        call["id"] = piece.get("id") or call["id"]
                        function = piece.get("function") or {}
                        call["name"] += function.get("name") or ""
                        call["arguments"] += function.get("arguments") or ""
                    finish = choice.get("finish_reason") or finish
        if calls:
            yield "tool_calls", [{"id": c["id"], "function": {"name": c["name"], "arguments": _json_or_text(c["arguments"])}}
                                 for _, c in sorted(calls.items())]
        self.stats = make_stats({
            "eval_count": usage.get("completion_tokens", 0),
            "eval_duration": usage.get("completion_time", 0) * 1e9,
            "prompt_eval_count": usage.get("prompt_tokens", 0),
            "prompt_eval_duration": usage.get("prompt_time", 0) * 1e9,
            "done_reason": "length" if finish == "length" else "stop",
        }, first_token, time.perf_counter() - start)


def _json_or_text(text):
    try:
        return json.loads(text) if text else {}
    except json.JSONDecodeError:
        return text  # the agent reports arguments it cannot read


def to_openai_messages(messages):
    """Ollama-style messages to the OpenAI format Groq uses: tool calls need ids,
    their arguments are JSON text, and each tool result names the call it answers."""
    converted, waiting = [], []   # waiting: ids of tool calls not answered yet, in order
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = []
            for call in m["tool_calls"]:
                call_id = call.get("id") or f"call_{len(converted)}_{len(calls)}"
                arguments = call["function"].get("arguments", {})
                calls.append({"id": call_id, "type": "function",
                              "function": {"name": call["function"]["name"],
                                           "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments)}})
            waiting = [c["id"] for c in calls]
            converted.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": calls})
        elif m["role"] == "tool":
            converted.append({"role": "tool", "tool_call_id": waiting.pop(0) if waiting else "call_unknown",
                              "content": m["content"]})
        else:
            converted.append({"role": m["role"], "content": m["content"]})
    return converted


def _read_events(response):
    """The JSON chunks of an OpenAI-style stream ("data: {...}" lines, ending with "data: [DONE]")."""
    try:
        for line in response.iter_lines():
            line = line.decode("utf-8") if isinstance(line, bytes) else line
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            chunk = json.loads(data)
            if not isinstance(chunk, dict):
                raise ValueError("not a JSON object")
            yield chunk
    except requests.RequestException:
        raise OllamaError("The connection to Groq was lost during the answer.") from None
    except ValueError:
        raise OllamaError("Groq sent a reply that could not be read.") from None


def _read_lines(response):
    """The JSON objects Ollama streams, one per line. A lost connection or a garbled
    line becomes an OllamaError, so callers can report it instead of crashing."""
    try:
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise ValueError("not a JSON object")
                yield data
    except requests.RequestException:
        raise OllamaError("The connection to Ollama was lost during the answer.") from None
    except ValueError:
        raise OllamaError("Ollama sent a reply that could not be read.") from None


def make_stats(final, first_token_seconds, wall_seconds):
    """Timing for one answer. Token counts and generation time come from
    Ollama's own counters (nanoseconds), not from counting stream chunks."""
    ns = 1e9
    tokens = final.get("eval_count", 0)
    eval_s = final.get("eval_duration", 0) / ns
    prompt_s = final.get("prompt_eval_duration", 0) / ns
    return {
        "tokens_generated": tokens,
        # generation speed: tokens / time spent generating them
        "tokens_per_second": round(tokens / eval_s, 2) if eval_s > 0 else None,
        # from sending the request to receiving the first piece of text
        "time_to_first_token_ms": round(first_token_seconds * 1000, 1) if first_token_seconds is not None else None,
        "prompt_tokens": final.get("prompt_eval_count", 0),
        "prompt_processing_ms": round(prompt_s * 1000, 1),
        "model_load_ms": round(final.get("load_duration", 0) / ns * 1000, 1),
        "total_time_seconds": round(wall_seconds, 3),
        # "stop" = finished, "length" = hit the max tokens limit
        "done_reason": final.get("done_reason"),
    }
