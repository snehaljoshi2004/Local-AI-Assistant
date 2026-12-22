"""Web chat for local models served by Ollama.

Each browser tab keeps its own conversation and sends it with every message,
so the server stores nothing between requests and users never share a chat.
"""

import json
import os
import threading

from flask import Flask, render_template_string, request, jsonify, Response

import ollama_client as ollama
from agent import ToolBox, run_agent

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024  # refuse requests over 1 MB

CONTEXT_MESSAGES = 10      # the last 5 exchanges are sent to the model
MAX_MESSAGE_CHARS = 8000   # longest question a user can send
MAX_CHAT_CHARS = 100_000   # all messages together (the model's own answers can be long)
MAX_TOKENS_LIMIT = 4096    # highest "Max tokens" accepted (for the answer)
THINKING_BUDGET = 4096     # extra tokens allowed for thinking before the answer
OPTIONS = {"num_ctx": ollama.CONTEXT_WINDOW}  # same for loading and answering, so Ollama never reloads
BENCHMARK_PROMPT = "What is artificial intelligence? Answer in 2-3 sentences."

# model name -> what it can do, e.g. ["completion", "tools", "thinking"] (asked once per model)
_capabilities = {}


def capabilities(model):
    if model not in _capabilities:
        try:
            _capabilities[model] = ollama.model_capabilities(model)
        except ollama.OllamaError:
            return []  # not cached: Ollama may be off or the model missing
    return _capabilities[model]


def can_think(model):
    return "thinking" in capabilities(model)


def can_use_tools(model):
    return "tools" in capabilities(model)


# One MCP server for the whole web app, started the first time tools are used
_toolbox = None
_toolbox_lock = threading.Lock()


def get_toolbox():
    """The shared MCP server; started again if it has stopped."""
    global _toolbox
    with _toolbox_lock:
        if _toolbox is None or not _toolbox.alive:
            _toolbox = ToolBox()
        return _toolbox


class BadRequest(ValueError):
    """The browser sent something invalid."""


def read_model(data):
    if not isinstance(data, dict):
        raise BadRequest("Expected a JSON object.")
    model = data.get("model")
    if not isinstance(model, str) or not model.strip() or len(model) > 200:
        raise BadRequest("Choose a model.")
    return model


def read_number(data, key, default, low, high, cast):
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BadRequest(f"{key} must be a number.")
    if not low <= value <= high:
        raise BadRequest(f"{key} must be between {low} and {high}.")
    return cast(value)


def read_chat_request(data):
    """Check everything the browser sent for /chat."""
    model = read_model(data)
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("No messages sent.")
    clean = []
    for m in messages[-CONTEXT_MESSAGES:]:
        if (not isinstance(m, dict) or m.get("role") not in ("user", "assistant")
                or not isinstance(m.get("content"), str)):
            raise BadRequest("Each message needs a role (user or assistant) and text.")
        if m["role"] == "user" and len(m["content"]) > MAX_MESSAGE_CHARS:
            raise BadRequest(f"Messages can be at most {MAX_MESSAGE_CHARS} characters.")
        clean.append({"role": m["role"], "content": m["content"]})
    if sum(len(m["content"]) for m in clean) > MAX_CHAT_CHARS:
        raise BadRequest("The conversation is too long. Start a new chat.")
    if clean[-1]["role"] != "user" or not clean[-1]["content"].strip():
        raise BadRequest("The last message must be a question from the user.")
    options = {
        **OPTIONS,
        "temperature": read_number(data, "temperature", 0.7, 0, 2, float),
        "num_predict": read_number(data, "max_tokens", 2048, 1, MAX_TOKENS_LIMIT, int),
    }
    think = data.get("think", False)
    use_tools = data.get("tools", False)
    if not isinstance(think, bool) or not isinstance(use_tools, bool):
        raise BadRequest("think and tools must be true or false.")
    if think:
        # Ollama counts thinking tokens too, so "Max tokens" alone would run out while thinking
        options["num_predict"] += THINKING_BUDGET
    return model, clean, options, think, use_tools


@app.errorhandler(BadRequest)
def bad_request(error):
    return jsonify({"error": str(error)}), 400


@app.errorhandler(ollama.OllamaError)
def ollama_error(error):
    return jsonify({"error": str(error)}), 502


@app.route('/')
def index():
    startup_error = None
    try:
        models = ollama.list_models()
        if not models:
            startup_error = "No models installed. Run: ollama pull qwen3.5:4b"
    except ollama.OllamaError as e:
        models, startup_error = [], str(e)
    return render_template_string(
        HTML_TEMPLATE,
        models=models,
        current_model=ollama.pick_default_model(models),
        startup_error=startup_error,
        context_messages=CONTEXT_MESSAGES,
        max_tokens_limit=MAX_TOKENS_LIMIT,
        backend=ollama.backend_label(),
    )


@app.route('/health')
def health():
    """For hosting platforms: is the app up, and where do answers come from?"""
    return jsonify({"status": "ok", "backend": ollama.backend_label()})


@app.route('/load', methods=['POST'])
def load():
    model = read_model(request.get_json(silent=True))
    seconds = ollama.load_model(model, OPTIONS)
    return jsonify({"seconds": seconds, "can_think": can_think(model), "can_use_tools": can_use_tools(model)})


@app.route('/chat', methods=['POST'])
def chat():
    model, messages, options, think, use_tools = read_chat_request(request.get_json(silent=True))
    think = think if can_think(model) else None
    use_tools = use_tools and can_use_tools(model)

    def plain_answer():
        stream = ollama.Stream(model, messages=messages, options=options, think=think)
        for kind, text in stream.events():
            yield kind, text
        yield "done", stream.stats

    def send(event):
        return "data: " + json.dumps(event) + "\n\n"

    def events():
        # If the browser stops reading (Stop button or closed tab), this generator
        # is closed, which closes the connection to Ollama and stops the model.
        try:
            source = (run_agent(model, messages, get_toolbox(), options=options, think=think)
                      if use_tools else plain_answer())
            for kind, value in source:
                if kind in ("thinking", "text"):
                    yield send({"type": kind, "text": value})
                elif kind == "done":
                    yield send({"type": "done", "stats": value})
                else:  # tool_call / tool_result
                    yield send({"type": kind, **value})
        except (ollama.OllamaError, RuntimeError) as e:
            yield send({"type": "error", "message": str(e)})

    return Response(events(), mimetype='text/event-stream',
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route('/benchmark', methods=['POST'])
def benchmark():
    """Speed of one short answer. The model is loaded first, so loading time
    is reported separately instead of being counted as generation time."""
    model = read_model(request.get_json(silent=True))
    load_seconds = ollama.load_model(model, OPTIONS)
    stream = ollama.Stream(model, messages=[{"role": "user", "content": BENCHMARK_PROMPT}],
                           options={**OPTIONS, "temperature": 0},
                           think=False if can_think(model) else None)
    for _ in stream:
        pass
    return jsonify({**stream.stats, "load_seconds": load_seconds})


HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Local AI Assistant</title>
    <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='7' fill='%232f6f5e'/><path d='M8 9h16a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-9l-5 4v-4H8a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2z' fill='none' stroke='white' stroke-width='2' stroke-linejoin='round'/></svg>">
    <style>
        /* Colours follow the system's light or dark setting */
        :root {
            --bg: #f7f7f5; --panel: #ffffff; --text: #1c1c1a; --muted: #6b6b66;
            --line: #e4e4df; --accent: #2f6f5e; --on-accent: #ffffff;
            --user: #ecece7; --code: #f0f0eb; --error: #b3261e;
            --mono: ui-monospace, Consolas, "Cascadia Mono", monospace;
        }
        @media (prefers-color-scheme: dark) {
            :root {
                --bg: #161615; --panel: #1d1d1b; --text: #e8e8e3; --muted: #9a9a93;
                --line: #2e2e2b; --accent: #6fb39f; --on-accent: #10201b;
                --user: #262624; --code: #232321; --error: #f2b8b5;
            }
        }
        * { box-sizing: border-box; margin: 0; }
        body {
            font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif;
            background: var(--bg); color: var(--text);
            height: 100vh; display: grid; grid-template-columns: 250px 1fr;
        }

        /* ---------- sidebar ---------- */
        aside {
            border-right: 1px solid var(--line); background: var(--panel);
            padding: 18px 16px; display: flex; flex-direction: column; gap: 18px; overflow-y: auto;
        }
        h1 { font-size: 15px; font-weight: 600; }
        h1 small { display: block; font-weight: 400; color: var(--muted); font-size: 12px; margin-top: 2px; }
        .field-label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 5px; }
        .row { display: flex; justify-content: space-between; align-items: baseline; }
        select, input[type="number"] {
            width: 100%; padding: 6px 8px; border: 1px solid var(--line); border-radius: 6px;
            background: var(--bg); color: var(--text); font: inherit; font-size: 14px;
        }
        input[type="range"] { width: 100%; accent-color: var(--accent); }
        .check { display: flex; gap: 8px; align-items: center; font-size: 14px; cursor: pointer; }
        .check input { accent-color: var(--accent); width: 15px; height: 15px; }
        .check:has(input:disabled) { color: var(--muted); cursor: default; }
        .buttons { display: flex; gap: 8px; }
        .buttons button { flex: 1; }
        button {
            font: inherit; font-size: 14px; padding: 7px 12px; border-radius: 6px; cursor: pointer;
            border: 1px solid var(--line); background: var(--panel); color: var(--text);
        }
        button:hover:not(:disabled) { border-color: var(--muted); }
        button.primary { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
        button.primary:hover:not(:disabled) { filter: brightness(1.08); }
        button:disabled, select:disabled { opacity: 0.5; cursor: default; }
        .stats {
            margin-top: auto; border-top: 1px solid var(--line); padding-top: 12px;
            font: 12px/1.8 var(--mono); color: var(--muted);
        }
        .stats dl { display: grid; grid-template-columns: auto 1fr; column-gap: 12px; }
        .stats dd { color: var(--text); margin: 0; }

        /* ---------- conversation ---------- */
        main { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
        .log { flex: 1; overflow-y: auto; padding: 28px 24px; }
        .turn { max-width: 760px; margin: 0 auto 22px; }
        .turn.user { display: flex; justify-content: flex-end; }
        .turn.user .bubble {
            background: var(--user); padding: 8px 13px; border-radius: 10px;
            max-width: 80%; white-space: pre-wrap; overflow-wrap: anywhere;
        }
        .meta { font: 12px var(--mono); color: var(--muted); margin-bottom: 6px; }
        .answer { overflow-wrap: anywhere; }
        .answer p { margin: 0 0 10px; }
        .answer h3, .answer h4, .answer h5, .answer h6 { margin: 16px 0 6px; font-size: 15px; font-weight: 600; }
        .answer h3 { font-size: 17px; }
        .answer ul, .answer ol { margin: 0 0 10px; padding-left: 22px; }
        .answer li { margin: 2px 0; }
        .answer li > ul, .answer li > ol { margin: 2px 0 0; }
        .answer table { border-collapse: collapse; margin: 6px 0 12px; font-size: 14px; display: block; overflow-x: auto; }
        .answer th, .answer td { border: 1px solid var(--line); padding: 5px 10px; text-align: left; vertical-align: top; }
        .answer th { background: var(--code); font-weight: 600; }
        .answer blockquote { border-left: 3px solid var(--line); margin: 0 0 10px; padding: 2px 12px; color: var(--muted); }
        .answer hr { border: 0; border-top: 1px solid var(--line); margin: 14px 0; }
        .answer a { color: var(--accent); }
        .answer > :last-child { margin-bottom: 0; }
        .answer pre {
            background: var(--code); border: 1px solid var(--line); border-radius: 6px;
            padding: 10px 12px; overflow-x: auto; white-space: pre; margin: 8px 0;
        }
        .answer code { font: 13px var(--mono); }
        .answer code { background: var(--code); padding: 1px 5px; border-radius: 4px; }
        .answer pre code { background: none; padding: 0; }
        .turn.error .answer { color: var(--error); white-space: pre-wrap; }
        .note { font-size: 13px; color: var(--muted); margin-top: 6px; }
        details.thinking { font-size: 13px; color: var(--muted); margin-bottom: 8px; }
        details.thinking summary { cursor: pointer; }
        details.thinking div {
            border-left: 2px solid var(--line); padding-left: 10px; margin-top: 4px; white-space: pre-wrap;
        }
        .empty { max-width: 760px; margin: 12vh auto 0; text-align: center; color: var(--muted); }
        .empty strong { display: block; color: var(--text); font-weight: 600; margin-bottom: 4px; }
        .benchmark { font: 13px/1.8 var(--mono); white-space: pre; }
        .tool-calls { font: 12px/1.7 var(--mono); color: var(--muted); margin-bottom: 8px; }
        .tool-calls .result { color: var(--text); }
        .tool-calls .failed { color: var(--error); }

        /* ---------- message box ---------- */
        .composer { border-top: 1px solid var(--line); padding: 14px 24px; }
        .box {
            max-width: 760px; margin: 0 auto; display: flex; gap: 8px; align-items: flex-end;
            border: 1px solid var(--line); background: var(--panel); border-radius: 10px; padding: 8px;
        }
        .box:focus-within { border-color: var(--muted); }
        textarea {
            flex: 1; border: 0; outline: 0; resize: none; background: transparent;
            color: var(--text); font: inherit; padding: 4px 6px;
        }
        #stop-btn { display: none; }
        .status { max-width: 760px; margin: 6px auto 0; font-size: 12px; color: var(--muted); }

        /* narrow screens: settings above the conversation */
        @media (max-width: 760px) {
            body { grid-template-columns: 1fr; grid-template-rows: auto 1fr; }
            aside { border-right: 0; border-bottom: 1px solid var(--line); gap: 12px; }
            .stats { display: none; }
        }
    </style>
</head>
<body>
    <aside>
        <h1>Local AI Assistant<small>{{ backend }}</small></h1>

        <div>
            <label class="field-label" for="model-select">Model</label>
            <select id="model-select" {% if not models %}disabled{% endif %}>
                {% for model in models %}
                <option value="{{ model }}" {% if model == current_model %}selected{% endif %}>{{ model }}</option>
                {% endfor %}
            </select>
        </div>

        <div>
            <div class="row">
                <label class="field-label" for="temperature">Temperature</label>
                <span class="field-label" id="temp-value">0.70</span>
            </div>
            <input type="range" id="temperature" min="0" max="1" step="0.05" value="0.7">
        </div>

        <div title="Longest answer, in tokens. Thinking gets extra room on top.">
            <label class="field-label" for="max-tokens">Max tokens</label>
            <input type="number" id="max-tokens" min="50" max="{{ max_tokens_limit }}" value="2048" step="256">
        </div>

        <label class="check" title="Only for models that can think before answering">
            <input type="checkbox" id="think" disabled> Think before answering
        </label>

        <label class="check" title="Calculator, current time and live weather, from the project's MCP server. Only for models that can call tools.">
            <input type="checkbox" id="tools" disabled> Use tools
        </label>

        <div class="buttons">
            <button id="clear-btn" class="primary">New chat</button>
            <button id="benchmark-btn">Benchmark</button>
        </div>

        <div class="stats">
            Last answer
            <dl>
                <dt>speed</dt><dd id="stat-speed">-</dd>
                <dt>first token</dt><dd id="stat-ttft">-</dd>
                <dt>tokens</dt><dd id="stat-tokens">-</dd>
                <dt>model load</dt><dd id="stat-load">-</dd>
            </dl>
        </div>
    </aside>

    <main>
        <div class="log" id="chat-container"></div>

        <div class="composer">
            <div class="box">
                <textarea id="message-input" rows="2" placeholder="Message {{ current_model or 'a model' }}"></textarea>
                <button id="send-btn" class="primary">Send</button>
                <button id="stop-btn">Stop</button>
            </div>
            <div class="status" id="status">
                {% if startup_error %}{{ startup_error }}{% else %}Loading {{ current_model }}...{% endif %}
            </div>
        </div>
    </main>

    <script>
        const MODELS = {{ models|tojson }};
        const STARTUP_ERROR = {{ startup_error|tojson }};
        const CONTEXT_MESSAGES = {{ context_messages }};

        const chatContainer = document.getElementById('chat-container');
        const messageInput = document.getElementById('message-input');
        const sendBtn = document.getElementById('send-btn');
        const stopBtn = document.getElementById('stop-btn');
        const clearBtn = document.getElementById('clear-btn');
        const modelSelect = document.getElementById('model-select');
        const temperatureSlider = document.getElementById('temperature');
        const tempValue = document.getElementById('temp-value');
        const maxTokensInput = document.getElementById('max-tokens');
        const thinkBox = document.getElementById('think');
        const toolsBox = document.getElementById('tools');
        const benchmarkBtn = document.getElementById('benchmark-btn');
        const statusDiv = document.getElementById('status');

        // This tab's conversation. It lives only in this page and is sent with
        // every message, so other tabs and other users never see it.
        let history = [];
        let busy = false;          // a reply is streaming or a model is loading
        let controller = null;     // lets the Stop button cancel the reply

        temperatureSlider.addEventListener('input', function() {
            tempValue.textContent = parseFloat(this.value).toFixed(2);
        });

        function setBusy(value) {
            busy = value;
            const noModel = MODELS.length === 0;
            sendBtn.disabled = value || noModel;
            benchmarkBtn.disabled = value || noModel;
            modelSelect.disabled = value || noModel;
        }

        function setStatus(text) {
            statusDiv.textContent = text;
        }

        function showStats(stats) {
            const set = (id, text) => document.getElementById(id).textContent = text;
            set('stat-speed', stats.tokens_per_second ? `${stats.tokens_per_second} tok/s` : '-');
            set('stat-ttft', stats.time_to_first_token_ms != null ? `${Math.round(stats.time_to_first_token_ms)} ms` : '-');
            set('stat-tokens', stats.tokens_generated ?? '-');
            set('stat-load', stats.model_load_ms != null ? `${(stats.model_load_ms / 1000).toFixed(1)} s` : '-');
        }

        // ---------- showing messages ----------

        function escapeHtml(text) {
            return text.replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
        }

        // Markdown as models write it: code blocks, headings, lists (one level of
        // nesting), tables, quotes, dividers, **bold**, *italic*, `code` and links.
        // Everything is escaped first, so the model's text can never become HTML.
        function renderMarkdown(text) {
            const parts = text.split('```');
            return parts.map((part, i) => {
                if (i % 2 === 1) {
                    // inside a code block: drop the language name on the first line
                    const code = part.replace(/^[\w+-]*\n/, '');
                    return '<pre><code>' + escapeHtml(code) + '</code></pre>';
                }
                return renderBlocks(escapeHtml(part));
            }).join('');
        }

        // **bold**, *italic*, `code` and [links](https://...) inside one line of escaped text
        function renderInline(text) {
            return text.split(/(`[^`\n]+`)/).map((part, i) => {
                if (i % 2 === 1) return '<code>' + part.slice(1, -1) + '</code>';   // nothing inside code changes
                return part
                    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
                    .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
                    .replace(/(^|[^*\w])\*(?![\s*])([^*\n]+?)\*(?!\w)/g, '$1<em>$2</em>');
            }).join('');
        }

        // Turns escaped text (no code blocks) into paragraphs, headings, lists and tables
        function renderBlocks(text) {
            const lines = text.split('\n');
            let html = '', paragraph = [];
            const lists = [];   // open lists, outermost first: 'ul' or 'ol'
            const endParagraph = () => {
                if (paragraph.length) html += '<p>' + paragraph.map(renderInline).join('<br>') + '</p>';
                paragraph = [];
            };
            const closeLists = (keep = 0) => {
                while (lists.length > keep) html += '</li></' + lists.pop() + '>';
            };
            const cells = row => row.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => renderInline(c.trim()));
            for (let i = 0; i < lines.length; i++) {
                const line = lines[i];
                let m;
                if (!line.trim()) { endParagraph(); closeLists(); continue; }
                if ((m = line.match(/^\s*(#{1,6})\s+(.*)$/))) {
                    endParagraph(); closeLists();
                    const level = Math.min(m[1].length + 2, 6);   // # becomes a small heading, not a page title
                    html += `<h${level}>${renderInline(m[2].replace(/\s#+\s*$/, ''))}</h${level}>`;
                    continue;
                }
                if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { endParagraph(); closeLists(); html += '<hr>'; continue; }
                if (line.trim().startsWith('|') && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
                    endParagraph(); closeLists();
                    const header = cells(line);
                    let body = '';
                    i += 2;
                    for (; i < lines.length && lines[i].trim().startsWith('|'); i++) {
                        body += '<tr>' + cells(lines[i]).map(c => '<td>' + c + '</td>').join('') + '</tr>';
                    }
                    i -= 1;
                    html += '<table><thead><tr>' + header.map(c => '<th>' + c + '</th>').join('') +
                            '</tr></thead><tbody>' + body + '</tbody></table>';
                    continue;
                }
                if ((m = line.match(/^(\s*)([-*+]|(\d+)[.)])\s+(.*)$/))) {
                    endParagraph();
                    const type = m[3] ? 'ol' : 'ul';
                    const depth = m[1].replace(/\t/g, '  ').length >= 2 ? 2 : 1;
                    if (lists.length > depth) closeLists(depth);
                    if (lists.length === depth && lists[depth - 1] !== type) closeLists(depth - 1);
                    if (lists.length === depth) {
                        html += '</li><li>';
                    } else {
                        while (lists.length < depth) {
                            lists.push(type);
                            // keep the model's numbering if a list restarts after a gap (3., 4., ...)
                            html += (type === 'ol' && m[3] && m[3] !== '1' ? `<ol start="${m[3]}">` : '<' + type + '>') + '<li>';
                        }
                    }
                    html += renderInline(m[4]);
                    continue;
                }
                if ((m = line.match(/^\s*&gt;\s?(.*)$/))) {
                    endParagraph(); closeLists();
                    html += '<blockquote>' + renderInline(m[1]) + '</blockquote>';
                    continue;
                }
                if (lists.length && /^\s+\S/.test(line)) {   // an indented line continues the list item
                    html += '<br>' + renderInline(line.trim());
                    continue;
                }
                closeLists();
                paragraph.push(line);
            }
            endParagraph();
            closeLists();
            return html;
        }

        function showEmptyState() {
            chatContainer.innerHTML = '';
            const div = document.createElement('div');
            div.className = 'empty';
            const title = document.createElement('strong');
            const text = document.createElement('div');
            if (MODELS.length === 0) {
                title.textContent = 'No model available';
                text.textContent = STARTUP_ERROR || 'Install a model with: ollama pull qwen3.5:4b';
            } else {
                title.textContent = 'Start a conversation';
                text.textContent = 'Answers run on your own computer. Each one shows how fast the model generated it.';
            }
            div.append(title, text);
            chatContainer.appendChild(div);
        }

        function clearEmptyState() {
            const empty = chatContainer.querySelector('.empty');
            if (empty) empty.remove();
        }

        function addUserTurn(text) {
            clearEmptyState();
            const turn = document.createElement('div');
            turn.className = 'turn user';
            const bubble = document.createElement('div');
            bubble.className = 'bubble';
            bubble.textContent = text;
            turn.appendChild(bubble);
            chatContainer.appendChild(turn);
            scrollToBottom();
        }

        // An answer: a line with the model and its speed, then the text
        function addAssistantTurn(metaText) {
            clearEmptyState();
            const turn = document.createElement('div');
            turn.className = 'turn assistant';
            const meta = document.createElement('div');
            meta.className = 'meta';
            meta.textContent = metaText;
            const answer = document.createElement('div');
            answer.className = 'answer';
            turn.append(meta, answer);
            chatContainer.appendChild(turn);
            scrollToBottom();
            return {turn, meta, answer};
        }

        function addNote(turn, text) {
            const note = document.createElement('div');
            note.className = 'note';
            note.textContent = text;
            turn.appendChild(note);
        }

        function scrollToBottom() {
            chatContainer.scrollTop = chatContainer.scrollHeight;
        }

        // ---------- talking to the server ----------

        async function postJson(url, body, signal) {
            const response = await fetch(url, {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(body),
                signal: signal
            });
            if (!response.ok) {
                let message = `Server error ${response.status}`;
                try { message = (await response.json()).error || message; } catch (e) {}
                throw new Error(message);
            }
            return response;
        }

        // Reads the server's stream of "data: {...}" events. A network read can
        // end in the middle of an event, so unfinished text is kept for the next read.
        async function readEvents(response, onEvent) {
            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            while (true) {
                const {done, value} = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, {stream: true});
                const events = buffer.split('\n\n');
                buffer = events.pop();
                for (const event of events) {
                    if (event.startsWith('data: ')) onEvent(JSON.parse(event.slice(6)));
                }
            }
        }

        async function sendMessage() {
            const message = messageInput.value.trim();
            if (!message || busy || MODELS.length === 0) return;

            addUserTurn(message);
            messageInput.value = '';
            history.push({role: 'user', content: message});

            setBusy(true);
            sendBtn.style.display = 'none';
            stopBtn.style.display = 'inline-block';
            controller = new AbortController();

            const model = modelSelect.value;
            const {turn, meta, answer: answerDiv} = addAssistantTurn(`${model} · waiting for the first token...`);
            let thinkingDiv = null, thinkingSummary = null, thinkingStarted = null, thinkingSeconds = null;
            let toolsDiv = null, toolCalls = 0;
            let answer = '', thinking = '', stats = null, failed = false, stopped = false;

            function finishThinking() {
                if (thinkingStarted && thinkingSeconds === null) {
                    thinkingSeconds = ((performance.now() - thinkingStarted) / 1000).toFixed(1);
                    thinkingSummary.textContent = `Thought for ${thinkingSeconds} s`;
                }
            }

            setStatus(`Generating with ${model}...`);
            try {
                const response = await postJson('/chat', {
                    model: model,
                    messages: history.slice(-CONTEXT_MESSAGES),
                    temperature: parseFloat(temperatureSlider.value),
                    max_tokens: parseInt(maxTokensInput.value) || 2048,
                    think: thinkBox.checked,
                    tools: toolsBox.checked
                }, controller.signal);

                await readEvents(response, event => {
                    if (event.type === 'thinking') {
                        if (!thinkingDiv) {
                            const details = document.createElement('details');
                            details.className = 'thinking';
                            thinkingSummary = document.createElement('summary');
                            thinkingSummary.textContent = 'Thinking...';
                            thinkingDiv = document.createElement('div');
                            details.append(thinkingSummary, thinkingDiv);
                            turn.insertBefore(details, answerDiv);
                            thinkingStarted = performance.now();
                            meta.textContent = `${model} · thinking...`;
                        }
                        thinking += event.text;
                        thinkingDiv.textContent = thinking;
                    } else if (event.type === 'text') {
                        finishThinking();
                        if (!answer) meta.textContent = `${model} · writing...`;
                        answer += event.text;
                        answerDiv.innerHTML = renderMarkdown(answer);
                    } else if (event.type === 'tool_call') {
                        finishThinking();
                        if (!toolsDiv) {
                            toolsDiv = document.createElement('div');
                            toolsDiv.className = 'tool-calls';
                            turn.insertBefore(toolsDiv, answerDiv);
                        }
                        toolCalls += 1;
                        const args = Object.entries(event.arguments || {})
                            .map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(', ');
                        const line = document.createElement('div');
                        line.textContent = `tool: ${event.name}(${args})`;
                        toolsDiv.appendChild(line);
                        meta.textContent = `${model} · calling ${event.name}...`;
                    } else if (event.type === 'tool_result') {
                        const line = document.createElement('div');
                        line.className = event.is_error ? 'failed' : 'result';
                        line.textContent = (event.is_error ? 'failed: ' : '→ ') + event.result;
                        toolsDiv.appendChild(line);
                        meta.textContent = `${model} · writing...`;
                    } else if (event.type === 'done') {
                        stats = event.stats;
                    } else if (event.type === 'error') {
                        throw new Error(event.message);
                    }
                    scrollToBottom();
                });
            } catch (error) {
                if (error.name === 'AbortError') {
                    stopped = true;
                } else {
                    failed = true;
                    turn.className = 'turn assistant error';
                    turn.querySelectorAll('details').forEach(d => d.remove());
                    meta.textContent = model;
                    answerDiv.textContent = 'Error: ' + error.message;
                    // forget the question, so sending it again doesn't repeat it
                    history.pop();
                }
            }

            if (!failed) {
                finishThinking();
                if (stats && stats.tokens_per_second) {
                    meta.textContent = `${model} · ${stats.tokens_per_second} tok/s · ${stats.tokens_generated} tokens` +
                        (toolCalls ? ` · ${toolCalls} tool call${toolCalls > 1 ? 's' : ''}` : '');
                    showStats(stats);
                } else {
                    meta.textContent = model;
                }
                let note = '';
                if (stopped) note = 'Stopped.';
                else if (stats && stats.done_reason === 'length')
                    note = answer ? 'Stopped at the max tokens limit.'
                                  : 'The model used all of the max tokens while thinking. Raise max tokens or turn off thinking.';
                else if (!answer) note = 'The model gave an empty answer.';
                if (note) addNote(turn, note);
                if (answer) history.push({role: 'assistant', content: answer});
                else history.pop();   // no answer: drop the question so the turns stay paired
            }
            setStatus(`Ready · ${model}`);

            controller = null;
            stopBtn.style.display = 'none';
            sendBtn.style.display = 'inline-block';
            setBusy(false);
            scrollToBottom();
            messageInput.focus();
        }

        function stopReply() {
            if (controller) controller.abort();
        }

        function newChat() {
            if (busy) return;
            history = [];
            showEmptyState();
            setStatus(`Ready · ${modelSelect.value}`);
            messageInput.focus();
        }

        // Loads the chosen model into memory now, so the first message doesn't wait for it
        async function loadModel() {
            const model = modelSelect.value;
            if (!model) return;
            messageInput.placeholder = `Message ${model}`;
            setBusy(true);
            setStatus(`Loading ${model}...`);
            try {
                const data = await (await postJson('/load', {model: model})).json();
                thinkBox.disabled = !data.can_think;
                if (!data.can_think) thinkBox.checked = false;
                toolsBox.disabled = !data.can_use_tools;
                if (!data.can_use_tools) toolsBox.checked = false;
                setStatus(`Ready · ${model} loaded in ${data.seconds} s`);
            } catch (error) {
                setStatus(`Could not load ${model}: ${error.message}`);
            }
            setBusy(false);
        }

        async function runBenchmark() {
            if (busy) return;
            const model = modelSelect.value;
            setBusy(true);
            setStatus(`Running benchmark on ${model}...`);
            try {
                const data = await (await postJson('/benchmark', {model: model})).json();
                const {answer} = addAssistantTurn(`benchmark · ${model}`);
                answer.className = 'answer benchmark';
                answer.textContent =
                    `speed          ${data.tokens_per_second} tok/s\n` +
                    `first token    ${Math.round(data.time_to_first_token_ms)} ms\n` +
                    `tokens         ${data.tokens_generated}\n` +
                    `total time     ${data.total_time_seconds} s\n` +
                    `model load     ${data.load_seconds} s (before the test, not counted above)`;
                showStats({...data, model_load_ms: data.load_seconds * 1000});
                setStatus(`Ready · ${model}`);
            } catch (error) {
                setStatus(`Benchmark failed: ${error.message}`);
            }
            setBusy(false);
        }

        sendBtn.addEventListener('click', sendMessage);
        stopBtn.addEventListener('click', stopReply);
        messageInput.addEventListener('keydown', (e) => {
            // not while an input method (e.g. for Hindi) is still composing a word
            if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
                e.preventDefault();
                sendMessage();
            }
        });
        clearBtn.addEventListener('click', newChat);
        modelSelect.addEventListener('change', loadModel);
        benchmarkBtn.addEventListener('click', runBenchmark);

        showEmptyState();
        if (MODELS.length === 0) setBusy(false);   // disables Send and Benchmark
        else loadModel();
    </script>
</body>
</html>
"""

if __name__ == '__main__':
    # HOST=0.0.0.0 makes it reachable from other machines (needed inside Docker)
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    print("\n" + "="*60)
    print("LOCAL AI ASSISTANT - WEB CHAT")
    print("="*60)
    print(f"\nOpen http://127.0.0.1:{port} in your browser")
    print(f"Answers from: {ollama.backend_label()}")
    print("\nPress Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    app.run(host=host, port=port, threaded=True)
