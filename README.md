

https://github.com/user-attachments/assets/3e381930-585f-44b3-b34e-630e710ade6d

# Local AI Assistant

[![CI](https://github.com/snehaljoshi2004/Local-AI-Assistant/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/snehaljoshi2004/Local-AI-Assistant/actions/workflows/ci.yml)

A chat assistant that runs small language models entirely on a laptop through [Ollama](https://ollama.com), an agent that answers with tools from its own MCP server, and an evaluation that measures how well and how fast each model works on consumer hardware. Built with Python, Flask and the Ollama API.

**Live demo:** https://local-ai-assistant-17zn.onrender.com

The live demo is the same app, but free hosting has no GPU and only 512 MB of memory, too little for a local model. So it answers with `openai/gpt-oss-20b` on [Groq](https://groq.com)'s servers, and the questions you type there are sent to Groq. The local models and every result below run on a laptop with Ollama. The demo sleeps when nobody uses it, so the first page can take about a minute to open, and it stops answering for a while once the day's free Groq requests are used up.

## Demo

https://github.com/user-attachments/assets/3e381930-585f-44b3-b34e-630e710ade6d

## Features

- **Web chat interface** (`app/web_ui.py`): responses stream token by token, with code blocks formatted and a Stop button. Each browser tab keeps its own conversation (the last 5 exchanges are sent as context, and the server stores nothing). The model can be switched without restarting and is loaded as soon as it is chosen; temperature, maximum length and, for models that can think before answering, thinking are adjustable
- **Tool calling with MCP** (`app/agent.py`, `app/mcp_server.py`): an MCP server provides three tools: a calculator that parses the expression itself and never runs code, the current time in any timezone, and live weather from [Open-Meteo](https://open-meteo.com). The agent gives them to the model with Ollama's native tool calling, runs the calls the model makes and sends back the results until it answers. It works in the web chat ("Use tools") and in the terminal, and the same server works with any MCP client
- **Evaluation** (`app/benchmarks/evaluate.py`): every model answers the same 59 tasks and every answer is checked automatically against a known result (no model grades another):
  - 30 questions: 10 factual, 12 reasoning and 8 harder reasoning problems
  - 21 tool tasks, checking the right tool, the right arguments and the right final answer: single calls, 5 multi-step tasks (e.g. two weather calls and a subtraction), and 4 questions where no tool should be used
  - 8 structured-output tasks (extracting fields into JSON, including several people in one text and a field that must be null), with and without Ollama's schema enforcement
  - speed (tokens per second, time per answer) and GPU memory, measured during the same runs
- **Charts** of the evaluation results (`app/benchmarks/visualize_results.py`)
- **Docker** (`app/Dockerfile`): a small CPU image (no PyTorch) that runs the web chat with Gunicorn as a non-root user, using Ollama on the host computer. With a Groq API key it answers with `openai/gpt-oss-20b` on Groq instead, for a hosted demo on a free server
- **Tests** (`app/tests/`): 252 pytest tests against fake Ollama and Groq servers, so they need no Ollama, GPU, API key or internet and run in a few seconds
- **CI/CD** (`.github/workflows/ci.yml`): on every push and pull request, GitHub Actions runs the tests and builds and starts the Docker image. The live demo on Render is deployed only after both pass

## User Interface

The web chat: settings on the left, and every answer labelled with the model, its speed and its length.

![Local AI Assistant web interface](https://github.com/user-attachments/assets/96572890-5094-4c53-9bc4-a23c3cf600cf)

## Results

Four setups on the same 59 tasks, run once on an NVIDIA RTX 4050 laptop GPU (6 GB) with Windows 11 and Ollama 0.40.25: Ollama's default 4-bit models, temperature 0, a fixed seed and an 8,192-token context. All numbers come from `app/benchmarks/results/eval_20261222_124753.json`, which also holds every question, answer and tool call.

| Setup | Factual | Reasoning | Hard reasoning | Tool tasks | JSON, schema enforced | JSON, prompt only | Median time per answer | Tokens/s | GPU memory |
|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b | 10/10 | 12/12 | 8/8 | 21/21 | 8/8 | 8/8 | 0.92 s | 58 | 3,199 MB |
| qwen3.5:4b + thinking | 10/10 | 12/12 | 8/8 | 21/21 | 7/8 | 7/8 | 11.47 s | 57 | 3,199 MB |
| lfm3 | 10/10 | 12/12 | 5/8 | 16/21 | 8/8 | 8/8 | 0.38 s | 136 | 1,115 MB |
| llama3.2:3b | 10/10 | 10/12 | 4/8 | 14/21 | 7/8 | 6/8 | 0.45 s | 83 | 2,888 MB |

What the run shows:

- **Qwen 3.5 4B answered all 59 tasks correctly without thinking**, in a median 0.92 s per answer. These tasks do not reach its limit.
- **Thinking added nothing here and cost 12 times the time**: the same scores, but a median 11.47 s and 648 tokens per answer instead of 0.92 s and 46. On one extraction it thought for its whole 6,144-token budget without giving an answer, with and without schema enforcement.
- **lfm3 is the fastest and smallest** (136 tokens/s in 1.1 GB) and matched Qwen on factual, reasoning and JSON tasks, but called a tool on 3 of the 4 questions that need none (e.g. the weather in Paris for "What is the capital of France?") and got 3 of the 8 harder problems wrong.
- **Llama 3.2 3B made the most tool mistakes**: it used a tool on all 4 questions that need none (the calculator for a birthday greeting), calculated 17.5% of 3,280 as 17.5 × 3,280, and looked up the weather in Ahmedabad when asked about Mumbai.
- **Schema enforcement helped Llama**: without it, Llama returned the JSON schema itself instead of the extracted team members.

![Answer quality by task](app/benchmarks/visualizations/quality_by_task.png)

![Tool use step by step](app/benchmarks/visualizations/tool_use.png)

![Quality against speed](app/benchmarks/visualizations/quality_vs_speed.png)

## Installation

What you need:

- Python 3.11 or newer
- [Ollama](https://ollama.com/download) and at least one model. `qwen3.5:4b` did best in the evaluation and used about 3.2 GB of GPU memory; `lfm3` is the smallest and fastest, at about 1.1 GB
- A GPU is optional. Without one, Ollama runs the model on the CPU, which works but is slower (all speeds in this README were measured on a GPU)
- An internet connection only for downloading, and for the weather tool. After that everything runs offline, and nothing you type leaves the computer

Instead of Ollama, the app can also use your own free [Groq API key](https://console.groq.com) (set `GROQ_API_KEY`). Then no model or GPU is needed, but the answers come from Groq's servers, not your computer.

```bash
git clone https://github.com/snehaljoshi2004/Local-AI-Assistant.git
cd Local-AI-Assistant

# Virtual environment (on Windows: .venv\Scripts\activate)
python -m venv .venv
source .venv/bin/activate
pip install -r app/requirements.txt

# Download the models
ollama pull qwen3.5:4b
ollama pull llama3.2:3b   # optional: only for comparing models
ollama pull lfm3          # optional: smallest and fastest
```

The web chat starts with `qwen3.5:4b` if it is installed, otherwise `llama3.2:3b`, otherwise the first installed model. The evaluation compares all three.

## Usage

```bash
# Web chat, then open http://127.0.0.1:5000
python app/web_ui.py

# Chat in the terminal
python app/conversation.py

# Questions answered with tools (calculator, time, weather)
python app/agent.py "What is 18% of 2450?"
python app/agent.py                     # chat with tools
```

Terminal chat commands: `/model` switches model, `/temp` sets the temperature, `/think` turns thinking on or off for models that can think, `/save` saves the chat to `app/conversations/`, `/clear` starts over and `/exit` quits. Ctrl+C stops an answer early.

### Docker

With Ollama running on the computer:

```bash
docker compose -f app/docker-compose.yml up --build
```

Then open http://127.0.0.1:5000. The container reaches Ollama through `host.docker.internal` and is limited to 512 MB of memory, the size of a free hosting plan. Set `GROQ_API_KEY` in your shell before starting it to use Groq instead of Ollama.

### Hosting the demo

The live demo runs on [Render](https://render.com)'s free plan, which builds the Dockerfile itself. To host your own: create a Web Service from the repository with the Docker runtime, set **Root Directory** to `app`, add the environment variable `GROQ_API_KEY` with your Groq key, and set **Health Check Path** to `/health`. No other settings are needed; the app uses the port the host gives it. To deploy only code that passed CI, set **Auto-Deploy** to **After CI Checks Pass** in the service's settings.

### Tests

```bash
pip install -r app/requirements-dev.txt
python -m pytest app/tests
```

The tests use a fake Ollama server (`app/tests/conftest.py`) and the real MCP server. They cover the tools (including code the calculator must refuse), streaming and timing, the tool-calling loop, the web chat's input checks and per-tab history, the terminal chat, the hosted Groq mode, and the evaluation's grading and test set.

### Using the tools from other MCP clients

`app/mcp_server.py` is a standard MCP server over stdio, so other MCP clients can use the same tools. For example, in Claude Desktop's `claude_desktop_config.json` (use your own paths):

```json
{
  "mcpServers": {
    "local-ai-tools": {
      "command": "C:\\path\\to\\Local-AI-Assistant\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\Local-AI-Assistant\\app\\mcp_server.py"]
    }
  }
}
```

### Settings

Optional environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Where Ollama runs |
| `DEFAULT_MODEL` | (see above) | Model to start with |
| `HOST` | `127.0.0.1` | Address the web chat listens on (`0.0.0.0` makes it reachable from other machines) |
| `PORT` | `5000` | Port of the web chat |
| `GROQ_API_KEY` | (none) | If set, answers come from Groq instead of Ollama (hosted demo) |
| `GROQ_MODELS` | `openai/gpt-oss-20b` | Groq models to offer, separated by commas |

### Evaluation

```bash
pip install -r app/requirements-dev.txt   # extra packages for the evaluation, charts and tests
python app/benchmarks/evaluate.py              # qwen3.5:4b (with and without thinking), lfm3, llama3.2:3b
python app/benchmarks/evaluate.py --models llama3.2:3b --limit 3   # quick check
python app/benchmarks/visualize_results.py     # charts from the newest results
```

The tasks and their expected answers are in `app/benchmarks/prompts/test_suite.json`. The weather tasks need an internet connection. Answers are generated at temperature 0 with a fixed seed, so a rerun gives very similar results.

## Project Structure

```
Local-AI-Assistant/
├── README.md
├── .gitignore
├── .github/workflows/ci.yml           tests and Docker check on every push
└── app/
    ├── web_ui.py                      Flask chat interface with streaming
    ├── ollama_client.py               shared code for talking to Ollama (or Groq when hosted)
    ├── conversation.py                terminal chat with history
    ├── agent.py                       answers with tools (MCP client + tool-calling loop)
    ├── mcp_server.py                  MCP server: calculator, time, weather
    ├── Dockerfile                     small CPU image for the web chat
    ├── docker-compose.yml             runs it with Ollama on the host
    ├── requirements.txt               packages the app needs
    ├── requirements-dev.txt           plus evaluation, charts and tests
    ├── benchmarks/
    │   ├── evaluate.py                quality, tool use, structured output and speed
    │   ├── visualize_results.py       charts from the results
    │   ├── prompts/test_suite.json    59 tasks with expected answers
    │   ├── results/                   saved results (JSON)
    │   └── visualizations/            charts (PNG)
    └── tests/                         pytest tests (fake Ollama in conftest.py)
```

## Limitations

- The live demo does not run locally: it uses a larger model on Groq's servers, has a daily request limit, and is slow to open after a quiet period.
- Small local models have a knowledge cutoff and no internet access of their own; only the weather tool goes online. Small models also sometimes skip a tool or call it with wrong arguments.
- Only recent exchanges are sent to the model (the last 5 in the web chat, the last 10 in the terminal chat), so it forgets the start of long conversations.
- Speeds depend on the GPU and on what else is running; the numbers above are from one laptop and one run.
- 59 tasks show clear differences between models but are a small sample: one or two answers more or less change a score by several points.
