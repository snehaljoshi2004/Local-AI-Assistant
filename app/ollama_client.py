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
    """

    def __init__(self, model, prompt, options=None):
        self.model = model
        self.prompt = prompt
        self.options = options or {}
        self.stats = None

    def __iter__(self):
        payload = {"model": self.model, "prompt": self.prompt, "stream": True,
                   "options": self.options}
        start = time.perf_counter()
        first_token = None
        final = {}
        response = _post("/api/generate", payload, stream=True)
        with response:
            for line in response.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise OllamaError(f"Ollama error: {data['error']}")
                text = data.get("response", "")
                if text:
                    if first_token is None:
                        first_token = time.perf_counter() - start
                    yield text
                if data.get("done"):
                    final = data
        self.stats = make_stats(final, first_token, time.perf_counter() - start)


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
    }
