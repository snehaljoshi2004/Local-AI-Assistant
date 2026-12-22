"""An agent that answers with the help of tools from an MCP server.

It starts app/mcp_server.py, gives its tools to the model with Ollama's native
tool calling, runs every tool call the model asks for, sends back the results
and repeats until the model answers.

    python app/agent.py                          # chat in the terminal
    python app/agent.py "What is 25 * 4 + 10?"   # one question
    python app/agent.py --model llama3.2:3b "What time is it in Tokyo?"
"""

import argparse
import asyncio
import json
import sys
import threading
from pathlib import Path

from mcp import Client, StdioServerParameters

import ollama_client as ollama

# Folder of this script, so it works no matter where it is run from
BASE_DIR = Path(__file__).resolve().parent

SYSTEM_PROMPT = (
    "You can call tools. Use calculate for any arithmetic instead of working it out yourself, "
    "get_current_time for the current date or time, and get_weather for the current weather "
    "in a city. Base your answer on the tool results. If no tool fits, answer directly."
)
MAX_TOOL_ROUNDS = 5   # stop if the model keeps calling tools without answering


class ToolBox:
    """Starts an MCP server and lets ordinary (non-async) code list and call its tools.

    The MCP client is async, so it runs in its own thread with its own event loop;
    the methods below hand work to that thread and wait for the answer.

        with ToolBox() as tools:
            print(tools.names)
            print(tools.call("calculate", {"expression": "2 + 2"}))
    """

    def __init__(self, server_script=BASE_DIR / "mcp_server.py"):
        self._params = StdioServerParameters(command=sys.executable, args=[str(server_script)])
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._error = None
        self._client = None
        self.tools = []
        threading.Thread(target=self._loop.run_forever, daemon=True).start()
        self._main_task = asyncio.run_coroutine_threadsafe(self._keep_connected(), self._loop)
        if not self._ready.wait(timeout=60):
            raise RuntimeError("The MCP server did not start within 60 seconds.")
        if self._error:
            raise RuntimeError(f"Could not start the MCP server: {self._error}")

    async def _keep_connected(self):
        # The connection is opened and closed in this one task, as the MCP client requires.
        self._stop = asyncio.Event()
        try:
            async with Client(self._params) as client:
                self._client = client
                self.tools = (await client.list_tools()).tools
                self._ready.set()
                await self._stop.wait()
        except BaseException as e:
            self._error = e
            self._ready.set()

    @property
    def alive(self):
        """False once the MCP server has stopped (e.g. its process was killed)."""
        return self._error is None and not self._main_task.done()

    @property
    def names(self):
        return [t.name for t in self.tools]

    def ollama_tools(self):
        """The tools in the format Ollama expects."""
        return [{"type": "function",
                 "function": {"name": t.name, "description": t.description or "",
                              "parameters": t.input_schema}}
                for t in self.tools]

    def call(self, name, arguments):
        """Run a tool. Returns (result text, True if it failed)."""
        if name not in self.names:
            return f"There is no tool called '{name}'. Available: {', '.join(self.names)}.", True
        try:
            result = asyncio.run_coroutine_threadsafe(
                self._client.call_tool(name, arguments), self._loop).result(timeout=60)
        except Exception as e:
            return f"The tool failed: {e}", True
        if result.structured_content is not None:
            text = json.dumps(result.structured_content.get("result", result.structured_content), ensure_ascii=False)
        else:
            text = "\n".join(c.text for c in result.content if getattr(c, "text", None))
        if result.is_error:
            # the SDK adds this to every error message; the model only needs the reason
            text = text.removeprefix(f"Error executing tool {name}: ")
        return text, bool(result.is_error)

    def close(self):
        if self._client is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
            try:
                self._main_task.result(timeout=10)
            except Exception:
                pass
            self._client = None
        self._loop.call_soon_threadsafe(self._loop.stop)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def run_agent(model, messages, toolbox, options=None, think=None):
    """Answer the conversation, calling tools when the model asks for them.

    Yields ("thinking", text), ("text", text), ("tool_call", {name, arguments}),
    ("tool_result", {name, result, is_error}) and finally ("done", stats) for the
    last answer. Raises ollama.OllamaError if Ollama fails."""
    history = [{"role": "system", "content": SYSTEM_PROMPT}] + list(messages)
    options = {"num_ctx": ollama.CONTEXT_WINDOW, **(options or {})}
    tools = toolbox.ollama_tools()
    stream = None
    for _ in range(MAX_TOOL_ROUNDS):
        stream = ollama.Stream(model, messages=history, options=options, think=think, tools=tools)
        content, thinking, calls = "", "", []
        for kind, value in stream.events():
            if kind == "tool_calls":
                calls.extend(value)
                continue
            if kind == "text":
                content += value
            else:
                thinking += value
            yield kind, value

        if not calls:
            yield "done", stream.stats
            return

        # Keep the model's request in the history, then add one result per call
        assistant = {"role": "assistant", "content": content, "tool_calls": calls}
        if thinking:
            assistant["thinking"] = thinking
        history.append(assistant)
        for call in calls:
            function = call.get("function", {})
            name = function.get("name", "")
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):  # some models send the arguments as a JSON string
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            yield "tool_call", {"name": name, "arguments": arguments}
            result, is_error = toolbox.call(name, arguments)
            yield "tool_result", {"name": name, "result": result, "is_error": is_error}
            history.append({"role": "tool", "tool_name": name,
                            "content": ("Error: " + result) if is_error else result})

    yield "text", f"\n(Stopped after {MAX_TOOL_ROUNDS} rounds of tool calls without an answer.)"
    yield "done", stream.stats


def format_call(name, arguments):
    args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in arguments.items())
    return f"{name}({args})"


def ask(model, messages, toolbox, think):
    """Run one question in the terminal and print everything as it happens. Returns the answer."""
    answer = ""
    print("\n Assistant: ", end="", flush=True)
    try:
        for kind, value in run_agent(model, messages, toolbox, think=think):
            if kind == "text":
                answer += value
                print(value, end="", flush=True)
            elif kind == "tool_call":
                print(f"\n   [tool] {format_call(value['name'], value['arguments'])}", end="", flush=True)
            elif kind == "tool_result":
                label = "error" if value["is_error"] else "result"
                print(f"\n   [{label}] {value['result']}\n ", end="", flush=True)
    except ollama.OllamaError as e:
        print(f"Error: {e}", end="")
    except KeyboardInterrupt:
        print(" (stopped)", end="")
    print()
    return answer


def main():
    parser = argparse.ArgumentParser(description="Ask a local model questions it can answer with tools.")
    parser.add_argument("question", nargs="*", help="a question; leave out to chat")
    parser.add_argument("--model", help="Ollama model (default: the first installed preferred model)")
    parser.add_argument("--think", action="store_true", help="let models that can think do so first")
    args = parser.parse_args()

    try:
        installed = ollama.list_models()
    except ollama.OllamaError as e:
        print(e)
        return 1
    model = args.model or ollama.pick_default_model(installed)
    if model not in installed:
        print(f"Model '{model}' is not installed. Installed: {', '.join(installed) or 'none'}")
        return 1
    capabilities = ollama.model_capabilities(model)
    if "tools" not in capabilities:
        print(f"{model} cannot call tools. Try qwen3.5:4b or llama3.2:3b.")
        return 1
    think = args.think if "thinking" in capabilities else None

    with ToolBox() as toolbox:
        print(f"Model: {model} | Tools from the MCP server: {', '.join(toolbox.names)}")
        if args.question:
            ask(model, [{"role": "user", "content": " ".join(args.question)}], toolbox, think)
            return 0
        print("Ask a question (empty line or /exit to quit). Try: What's the weather in Ahmedabad?")
        messages = []
        while True:
            try:
                question = input("\n You: ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if not question or question.lower() == "/exit":
                break
            messages.append({"role": "user", "content": question})
            answer = ask(model, messages[-10:], toolbox, think)
            if answer:
                messages.append({"role": "assistant", "content": answer})
            else:
                messages.pop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
