"""The agent: the MCP connection and the tool-calling loop."""

import agent
from agent import run_agent
from conftest import reply

QUESTION = [{"role": "user", "content": "What is 25 * 4 + 10?"}]


def test_tools_from_the_mcp_server(toolbox):
    assert sorted(toolbox.names) == ["calculate", "get_current_time", "get_weather"]
    schema = {t["function"]["name"]: t["function"]["parameters"] for t in toolbox.ollama_tools()}
    assert schema["calculate"]["required"] == ["expression"]
    assert "timezone" in schema["get_current_time"]["properties"]


def test_calls_over_mcp(toolbox):
    assert toolbox.call("calculate", {"expression": "25 * 4 + 10"}) == ("110", False)
    text, failed = toolbox.call("calculate", {"expression": "1 / 0"})
    assert failed and text == "Division by zero."          # the SDK's prefix is removed
    text, failed = toolbox.call("send_email", {})
    assert failed and "no tool called 'send_email'" in text
    assert toolbox.call("calculate", {})[1]               # missing argument


def test_huge_results_do_not_hang_the_connection(toolbox):
    # used to block for 60 s: the client could not read a 5,000-digit number
    import time
    start = time.perf_counter()
    text, failed = toolbox.call("calculate", {"expression": "factorial(1000) * factorial(1000)"})
    assert failed and "too large" in text and time.perf_counter() - start < 5
    assert toolbox.alive and toolbox.call("calculate", {"expression": "1 + 1"}) == ("2", False)


def test_answer_without_tools(fake_ollama, toolbox):
    fake_ollama.replies.append(reply("Paris."))
    events = list(run_agent("llama3.2:3b", QUESTION, toolbox))
    assert "".join(v for k, v in events if k == "text") == "Paris."
    assert events[-1][0] == "done"
    sent = fake_ollama.chats()[0]
    assert sent["messages"][0]["role"] == "system"          # the system prompt comes first
    assert sent["options"]["num_ctx"] == 8192
    assert [t["function"]["name"] for t in sent["tools"]] == toolbox.names


def test_one_tool_call(fake_ollama, toolbox):
    fake_ollama.replies += [reply(tool_calls=[("calculate", {"expression": "25 * 4 + 10"})]), reply("It is 110.")]
    events = list(run_agent("llama3.2:3b", QUESTION, toolbox))
    assert ("tool_call", {"name": "calculate", "arguments": {"expression": "25 * 4 + 10"}}) in events
    assert ("tool_result", {"name": "calculate", "result": "110", "is_error": False}) in events
    second = fake_ollama.chats()[1]["messages"]
    # the model's request and the result go back in the history
    assert second[-2]["role"] == "assistant" and second[-2]["tool_calls"]
    assert second[-1] == {"role": "tool", "tool_name": "calculate", "content": "110"}


def test_arguments_as_a_json_string(fake_ollama, toolbox):
    fake_ollama.replies += [reply(tool_calls=[("calculate", '{"expression": "6 * 7"}')]), reply("42")]
    events = list(run_agent("llama3.2:3b", QUESTION, toolbox))
    assert ("tool_result", {"name": "calculate", "result": "42", "is_error": False}) in events


def test_failed_tool_is_reported_to_the_model(fake_ollama, toolbox):
    fake_ollama.replies += [reply(tool_calls=[("send_email", {"to": "x"})]), reply("Sorry.")]
    events = list(run_agent("llama3.2:3b", QUESTION, toolbox))
    assert [v["is_error"] for k, v in events if k == "tool_result"] == [True]
    assert fake_ollama.chats()[1]["messages"][-1]["content"].startswith("Error: ")


def test_stops_when_the_model_keeps_calling_tools(fake_ollama, toolbox):
    fake_ollama.replies += [reply(tool_calls=[("calculate", {"expression": "1+1"})])] * 10
    events = list(run_agent("llama3.2:3b", QUESTION, toolbox))
    assert len(fake_ollama.chats()) == agent.MAX_TOOL_ROUNDS
    assert "Stopped after" in "".join(v for k, v in events if k == "text")
    assert events[-1][0] == "done"


def test_thinking_is_kept_with_the_tool_call(fake_ollama, toolbox):
    fake_ollama.replies += [reply(thinking="Use the calculator.", tool_calls=[("calculate", {"expression": "2+2"})]),
                            reply("4")]
    list(run_agent("qwen3.5:4b", QUESTION, toolbox, think=True))
    assert fake_ollama.chats()[1]["messages"][-2]["thinking"] == "Use the calculator."
