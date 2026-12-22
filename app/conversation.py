"""Chat with a local model in the terminal, with conversation history."""

import json
from datetime import datetime
from pathlib import Path

import ollama_client as ollama

# Folder of this script, so it works no matter where it is run from
BASE_DIR = Path(__file__).resolve().parent


class Conversation:
    def __init__(self, model_name, max_history=10, temperature=0.7):
        self.model_name = model_name
        self.max_history = max_history      # exchanges kept and sent to the model
        self.temperature = temperature
        self.think = False                  # only used by models that can think
        self.messages = []

    def add_message(self, role: str, content: str):
        """Add a message to conversation history"""
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })

        # Keep only the last N exchanges
        if len(self.messages) > self.max_history * 2:
            self.messages = self.messages[-self.max_history * 2:]

    def can_think(self):
        try:
            return "thinking" in ollama.model_capabilities(self.model_name)
        except ollama.OllamaError:
            return False

    def send_message(self, user_input: str, on_text=None, on_thinking=None) -> str:
        """Send a message with the conversation so far and return the answer.
        on_text / on_thinking are called with each piece as it arrives.
        Ctrl+C stops the answer early; the part received so far is kept."""
        self.add_message("user", user_input)
        stream = ollama.Stream(
            self.model_name,
            # the model only needs role and content, not our timestamps
            messages=[{"role": m["role"], "content": m["content"]} for m in self.messages],
            options={"temperature": self.temperature},
            think=self.think if self.can_think() else None,
        )
        answer = ""
        try:
            for kind, text in stream.events():
                if kind == "thinking":
                    if on_thinking:
                        on_thinking(text)
                else:
                    answer += text
                    if on_text:
                        on_text(text)
        except KeyboardInterrupt:
            pass  # stopped by the user: keep what arrived
        except ollama.OllamaError:
            self.messages.pop()  # forget the question, so a retry doesn't repeat it
            raise

        if answer:
            self.add_message("assistant", answer)
        else:
            self.messages.pop()  # no answer: drop the question so turns stay paired
        return answer

    def clear_history(self):
        """Clear conversation history"""
        self.messages = []
        print("Conversation history cleared.")

    def save_conversation(self, filename: str = None):
        """Save conversation to file"""
        if filename is None:
            filename = f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        output_dir = BASE_DIR / "conversations"
        output_dir.mkdir(exist_ok=True)

        data = {
            "model": self.model_name,
            "timestamp": datetime.now().isoformat(),
            "messages": self.messages
        }

        filepath = output_dir / filename
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f" Conversation saved to: {filepath}")
        return filepath

    def load_conversation(self, filepath: str):
        """Load conversation from file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.model_name = data["model"]
        self.messages = data["messages"]
        print(f" Loaded conversation with {len(self.messages)} messages")


def choose_model(installed, current):
    """Ask which installed model to use; returns the current one if the answer is empty or wrong."""
    for i, name in enumerate(installed, 1):
        print(f"  {i}. {name}" + ("  (current)" if name == current else ""))
    answer = input("Model name or number: ").strip()
    if answer.isdigit() and 1 <= int(answer) <= len(installed):
        return installed[int(answer) - 1]
    if answer in installed:
        return answer
    if answer:
        print(f" '{answer}' is not installed.")
    return current


def run_conversation_cli():
    """Run interactive conversation in terminal"""
    print("\n" + "=" * 60)
    print("MULTI-TURN CONVERSATION MODE")
    print("=" * 60)

    try:
        installed = ollama.list_models()
    except ollama.OllamaError as e:
        print(f"\n {e}")
        return
    model = ollama.pick_default_model(installed)
    if model is None:
        print("\n No models installed. Run: ollama pull qwen3.5:4b")
        return

    print("\nCommands:")
    print("  /clear   - Clear conversation history")
    print("  /save    - Save conversation to file")
    print("  /model   - Switch model")
    print("  /temp    - Adjust temperature")
    print("  /think   - Turn thinking on or off (models that can think)")
    print("  /exit    - Exit conversation")
    print("Press Ctrl+C while the model is answering to stop it.")
    print("=" * 60)

    conv = Conversation(model_name=model)
    print(f"\n Model: {conv.model_name} | Temperature: {conv.temperature}")

    while True:
        try:
            user_input = input("\n You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n Goodbye!")
            break

        command = user_input.lower()
        if not user_input:
            continue

        elif command == "/exit":
            print("\n Goodbye!")
            break

        elif command == "/clear":
            conv.clear_history()

        elif command == "/save":
            conv.save_conversation()

        elif command == "/model":
            conv.model_name = choose_model(installed, conv.model_name)
            print(f" Model: {conv.model_name}")

        elif command == "/temp":
            try:
                temp = float(input("Enter temperature (0-2): ").strip())
                if not 0 <= temp <= 2:
                    raise ValueError
                conv.temperature = temp
                print(f" Temperature set to: {temp}")
            except ValueError:
                print(" Invalid temperature value (use a number from 0 to 2)")

        elif command == "/think":
            if not conv.can_think():
                print(f" {conv.model_name} cannot think before answering.")
            else:
                conv.think = not conv.think
                print(f" Thinking {'on' if conv.think else 'off'}")

        else:
            started = {"thinking": False}

            def show_thinking(text):
                if not started["thinking"]:
                    print("[thinking] ", end="", flush=True)
                    started["thinking"] = True
                print(text, end="", flush=True)

            def show_text(text):
                if started["thinking"]:
                    print("\n\n Assistant: ", end="", flush=True)
                    started["thinking"] = False
                print(text, end="", flush=True)

            print("\n Assistant: ", end="", flush=True)
            try:
                answer = conv.send_message(user_input, on_text=show_text, on_thinking=show_thinking)
                if not answer:
                    print("(no answer)", end="")
            except ollama.OllamaError as e:
                print(f"Error: {e}", end="")
            print()


if __name__ == "__main__":
    run_conversation_cli()
