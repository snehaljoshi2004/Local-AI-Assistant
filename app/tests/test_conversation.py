"""The terminal chat."""

import json

import pytest

import conversation
import ollama_client as ollama
from conftest import reply


def test_each_message_is_sent_once(fake_ollama):
    chat = conversation.Conversation("llama3.2:3b", temperature=0.2)
    chat.send_message("one")
    chat.send_message("two")
    sent = fake_ollama.chats()[-1]
    assert [m["content"] for m in sent["messages"] if m["role"] == "user"] == ["one", "two"]
    assert set(sent["messages"][0]) == {"role", "content"}       # no timestamps sent to the model
    assert sent["options"] == {"temperature": 0.2, "num_ctx": 8192}


def test_streamed_pieces_reach_the_screen(fake_ollama):
    fake_ollama.replies.append(reply("Hello there friend", thinking="hmm"))
    shown, thought = [], []
    chat = conversation.Conversation("qwen3.5:4b")
    chat.think = True
    answer = chat.send_message("hi", on_text=shown.append, on_thinking=thought.append)
    assert answer == "".join(shown) == "Hello there friend" and "".join(thought) == "hmm"
    assert fake_ollama.chats()[-1]["think"] is True


def test_history_is_trimmed(fake_ollama):
    chat = conversation.Conversation("llama3.2:3b", max_history=2)
    for i in range(5):
        chat.send_message(f"q{i}")
    assert len(chat.messages) == 4 and chat.messages[0]["content"] == "q3"


def test_failed_question_is_forgotten(fake_ollama):
    chat = conversation.Conversation("missing")
    with pytest.raises(ollama.OllamaError):
        chat.send_message("hi")
    assert chat.messages == []


def test_save(fake_ollama, tmp_path, monkeypatch):
    monkeypatch.setattr(conversation, "BASE_DIR", tmp_path)
    chat = conversation.Conversation("llama3.2:3b")
    chat.send_message("hi")
    saved = json.loads(chat.save_conversation("chat.json").read_text(encoding="utf-8"))
    assert saved["model"] == "llama3.2:3b" and [m["role"] for m in saved["messages"]] == ["user", "assistant"]


@pytest.mark.parametrize("typed, expected", [("2", "b"), ("c", "c"), ("", "a"), ("9", "a"), ("zzz", "a")])
def test_choose_model(monkeypatch, typed, expected):
    monkeypatch.setattr("builtins.input", lambda prompt: typed)
    assert conversation.choose_model(["a", "b", "c"], "a") == expected
