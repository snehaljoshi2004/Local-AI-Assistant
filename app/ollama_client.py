"""One place for talking to Ollama, so every script uses the same address,
error handling and timing."""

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

# Models to start with, best first, if installed (see pick_default_model)
PREFERRED_MODELS = ["qwen3.5:4b", "llama3.2:3b"]

# Seconds to wait for Ollama. Loading a 7B model for the first time can be slow.
TIMEOUT = 300


class OllamaError(Exception):
    """Ollama is not running, the model is missing, or Ollama returned an error."""


def _post(path, payload, stream=False):
    try:
        response = requests.post(f"{OLLAMA_URL}{path}", json=payload,
                                 stream=stream, timeout=TIMEOUT)
    except requests.ConnectionError:
        raise OllamaError(f"Cannot reach Ollama at {OLLAMA_URL}. Is Ollama running?") from None
    except requests.Timeout:
        raise OllamaError(f"Ollama did not answer within {TIMEOUT} seconds.") from None
    if response.status_code != 200:
        try:
            message = response.json().get("error", response.text)
        except ValueError:
            message = response.text
        raise OllamaError(f"Ollama error ({response.status_code}): {message}")
    return response


def list_models():
    """Names of the models installed in Ollama."""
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
    Returns (None, None) if the model is not loaded."""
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
    start = time.perf_counter()
    _post("/api/chat", {"model": model, "messages": [], "stream": False, "options": options or {}})
    return round(time.perf_counter() - start, 2)


def loaded_models():
    """Names of the models Ollama has in memory right now."""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/ps", timeout=10)
        response.raise_for_status()
    except requests.RequestException:
        return []
    return [m.get("name") or m.get("model") for m in response.json().get("models", [])]


def unload_model(model):
    """Free the memory a model uses (so the next model gets the whole GPU)."""
    _post("/api/generate", {"model": model, "keep_alive": 0, "stream": False})


def version():
    """Ollama's version, e.g. "0.40.21"."""
    try:
        return requests.get(f"{OLLAMA_URL}/api/version", timeout=10).json().get("version")
    except (requests.RequestException, ValueError):
        return None


def generate(model, prompt, options=None):
    """Return the whole answer to a prompt as one string."""
    payload = {"model": model, "prompt": prompt, "stream": False, "options": options or {}}
    return _post("/api/generate", payload).json().get("response", "")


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
