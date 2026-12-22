# Local AI Assistant

A chat assistant that runs small language models (about 2B–7B parameters) entirely on a laptop through [Ollama](https://ollama.com), an agent that answers with tools from its own MCP server, and a benchmark suite that measures how fast each model runs on consumer hardware. Built with Python, Flask and the Ollama API.

## Features

- **Web chat interface** (`app/web_ui.py`): responses stream token by token, with code blocks formatted and a Stop button. Each browser tab keeps its own conversation (the last 5 exchanges are sent as context, and the server stores nothing). The model can be switched without restarting and is loaded as soon as it is chosen; temperature, maximum length and, for models that can think before answering, thinking are adjustable
- **Benchmark suite**: time to first token, tokens per second and response length for every prompt, with RAM and CPU use and the model's memory (as reported by Ollama) recorded for each run
- **Structured output check**: asks the model for JSON, checks that the reply parses and has the expected fields, and retries once if it does not
- **Temperature experiment**: runs the same prompts at temperature 0 and 0.7 and compares how much the outputs vary
- **Tool calling with MCP** (`app/agent.py`, `app/mcp_server.py`): an MCP server provides three tools: a calculator that parses the expression itself and never runs code, the current time in any timezone, and live weather from [Open-Meteo](https://open-meteo.com). The agent gives them to the model with Ollama's native tool calling, runs the calls the model makes and sends back the results until it answers. It works in the web chat ("Use tools") and in the terminal, and the same server works with any MCP client
- **Charts** of all benchmark results (`app/benchmarks/visualize_results.py`)

## User Interface

The web chat: settings on the left, and every answer labelled with the model, its speed and its length.

![Local AI Assistant web interface](app/images/ui_overview.png)

## Results

Three models, 30 prompts in 4 categories (factual, reasoning, coding, creative), each run twice: 60 runs per model. Measured on an NVIDIA RTX 4050 laptop GPU (6 GB) with Ollama's default 4-bit models.

> **These speeds are too low and will be re-measured.** The scripts that produced them connected to Ollama at `localhost`, which on Windows adds about 2 seconds to every request (2.1 s, against 0.01 s for `127.0.0.1`), and they counted that wait as generation time. This adds about 2 s to the time to first token and lowers tokens per second most for short answers. The only run with per-request timings saved (Llama 3.2, `app/benchmarks/results/phase1_llama3.2_3b_20260329_024227.json`) shows about 61 tokens per second after the first token, against the 20 reported. The code now connects to `127.0.0.1` and takes speeds from Ollama's own counters.

| Model | Avg tokens/s | Median tokens/s | Time to first token | Avg response length |
|---|---|---|---|---|
| Phi-3 Mini (3.8B) | **27.7** | **24.7** | **2.19 s** | 129 tokens |
| Llama 3.2 (3B) | 20.1 | 18.6 | 2.53 s | 93 tokens |
| Mistral (7B) | 14.2 | 14.6 | 2.32 s | 118 tokens |

Average tokens per second by category:

| Category | Phi-3 Mini | Llama 3.2 | Mistral |
|---|---|---|---|
| Factual | **25.4** | 13.0 | 12.2 |
| Reasoning | **25.1** | 20.0 | 14.1 |
| Coding | **32.7** | 25.9 | 18.0 |
| Creative | **30.3** | 26.3 | 13.8 |

- **Phi-3 Mini was the fastest in every category**, despite being slightly larger than Llama 3.2.
- **Mistral was the slowest but the most consistent**: its speed varied least between runs (standard deviation 3.9 tokens/s, against 11–12 for the two smaller models).
- **These numbers measure speed, not answer quality.**

![Speed comparison](app/benchmarks/visualizations/performance_comparison.png)

![Speed by category](app/benchmarks/visualizations/category_breakdown.png)

![Time to first token](app/benchmarks/visualizations/ttft_comparison.png)

The raw results are in `app/benchmarks/results/`.

## Installation

Needs Python 3.11 or newer and [Ollama](https://ollama.com/download).

```bash
git clone https://github.com/snehaljoshi2004/Local-AI-Assistant.git
cd Local-AI-Assistant

# Virtual environment (on Windows: .venv\Scripts\activate)
python -m venv .venv
source .venv/bin/activate
pip install -r app/requirements.txt

# Download the models
ollama pull qwen3.5:4b
ollama pull llama3.2:3b
```

The web chat starts with `qwen3.5:4b` if it is installed, otherwise `llama3.2:3b`, otherwise the first installed model. To rerun the older three-model comparison, also pull `phi3:mini` and `mistral`.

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

### Benchmarks

```bash
python app/benchmarks/benchmark_phase1.py              # one model: speed, first-token time, system usage
python app/benchmarks/phase2_json_temperature.py       # JSON validation and temperature 0 vs 0.7
python app/benchmarks/phase3_model_comparison.py       # all three models on the 30-prompt suite
python app/benchmarks/visualize_results.py             # charts from the latest results
```

The 30 test prompts are in `app/benchmarks/prompts/test_suite.json`.

## Project Structure

```
Local-AI-Assistant/
├── README.md
├── .gitignore
└── app/
    ├── web_ui.py                      Flask chat interface with streaming
    ├── ollama_client.py               shared code for talking to Ollama
    ├── conversation.py                terminal chat with history
    ├── agent.py                       answers with tools (MCP client + tool-calling loop)
    ├── mcp_server.py                  MCP server: calculator, time, weather
    ├── requirements.txt
    ├── images/                        interface screenshot
    └── benchmarks/
        ├── benchmark_phase1.py        single-model benchmark
        ├── phase2_json_temperature.py JSON validation and temperature experiment
        ├── phase3_model_comparison.py multi-model comparison
        ├── visualize_results.py       charts
        ├── prompts/test_suite.json    30 prompts in 4 categories
        ├── results/                   saved results (JSON)
        └── visualizations/            charts (PNG)
```

## Limitations

- Small local models have a knowledge cutoff and no internet access of their own; only the weather tool goes online. Small models also sometimes skip a tool or call it with wrong arguments.
- Only recent exchanges are sent to the model (the last 5 in the web chat, the last 10 in the terminal chat), so it forgets the start of long conversations.
- Speeds depend on the GPU and on what else is running; the numbers above are from one laptop.
