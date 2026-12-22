"""Web chat for local models served by Ollama.

Each browser tab keeps its own conversation and sends it with every message,
so the server stores nothing between requests and users never share a chat.
"""

import json
import os

from flask import Flask, render_template_string, request, jsonify, Response

import ollama_client as ollama

app = Flask(__name__)

CONTEXT_MESSAGES = 10      # the last 5 exchanges are sent to the model
MAX_MESSAGE_CHARS = 8000   # longest single message accepted
MAX_TOKENS_LIMIT = 4096    # highest "Max Tokens" accepted
BENCHMARK_PROMPT = "What is artificial intelligence? Answer in 2-3 sentences."

# model name -> True/False: can it think before answering? (asked once per model)
_can_think = {}


def can_think(model):
    if model not in _can_think:
        try:
            _can_think[model] = "thinking" in ollama.model_capabilities(model)
        except ollama.OllamaError:
            return False  # not cached: Ollama may be off or the model missing
    return _can_think[model]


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
        if len(m["content"]) > MAX_MESSAGE_CHARS:
            raise BadRequest(f"Messages can be at most {MAX_MESSAGE_CHARS} characters.")
        clean.append({"role": m["role"], "content": m["content"]})
    if clean[-1]["role"] != "user" or not clean[-1]["content"].strip():
        raise BadRequest("The last message must be a question from the user.")
    options = {
        "temperature": read_number(data, "temperature", 0.7, 0, 2, float),
        "num_predict": read_number(data, "max_tokens", 300, 1, MAX_TOKENS_LIMIT, int),
    }
    think = data.get("think", False)
    if not isinstance(think, bool):
        raise BadRequest("think must be true or false.")
    return model, clean, options, think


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
    )


@app.route('/load', methods=['POST'])
def load():
    model = read_model(request.get_json(silent=True))
    seconds = ollama.load_model(model)
    return jsonify({"seconds": seconds, "can_think": can_think(model)})


@app.route('/chat', methods=['POST'])
def chat():
    model, messages, options, think = read_chat_request(request.get_json(silent=True))
    stream = ollama.Stream(model, messages=messages, options=options,
                           think=think if can_think(model) else None)

    def events():
        # If the browser stops reading (Stop button or closed tab), this generator
        # is closed, which closes the connection to Ollama and stops the model.
        try:
            for kind, text in stream.events():
                yield "data: " + json.dumps({"type": kind, "text": text}) + "\n\n"
            yield "data: " + json.dumps({"type": "done", "stats": stream.stats}) + "\n\n"
        except ollama.OllamaError as e:
            yield "data: " + json.dumps({"type": "error", "message": str(e)}) + "\n\n"

    return Response(events(), mimetype='text/event-stream',
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route('/benchmark', methods=['POST'])
def benchmark():
    """Speed of one short answer. The model is loaded first, so loading time
    is reported separately instead of being counted as generation time."""
    model = read_model(request.get_json(silent=True))
    load_seconds = ollama.load_model(model)
    stream = ollama.Stream(model, messages=[{"role": "user", "content": BENCHMARK_PROMPT}],
                           options={"temperature": 0},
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
    <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🤖</text></svg>">
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: #0f3460;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #e94560 0%, #533483 100%);
            color: white;
            padding: 20px 30px;
        }
        
        .header h1 {
            font-size: 28px;
            margin-bottom: 5px;
        }
        
        .header p {
            opacity: 0.9;
            font-size: 14px;
        }
        
        .controls {
            padding: 20px 30px;
            background: #1a1a2e;
            border-bottom: 1px solid #16213e;
            display: flex;
            gap: 20px;
            flex-wrap: wrap;
            align-items: center;
        }
        
        .control-group {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .control-group label {
            font-weight: 600;
            color: #e0e0e0;
        }
        
        select, input {
            padding: 8px 12px;
            border: 1px solid #533483;
            border-radius: 8px;
            font-size: 14px;
            background: #16213e;
            color: white;
        }
        
        button {
            padding: 8px 16px;
            background: #e94560;
            color: white;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 14px;
            font-weight: 600;
            transition: all 0.3s;
        }
        
        button:hover {
            background: #c73e56;
            transform: translateY(-2px);
        }
        
        button.danger {
            background: #dc2626;
        }
        
        button.danger:hover {
            background: #b91c1c;
        }
        
        .chat-container {
            height: 500px;
            overflow-y: auto;
            padding: 20px 30px;
            background: #16213e;
        }
        
        .message {
            margin-bottom: 20px;
            display: flex;
            animation: fadeIn 0.3s ease-in;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .message.user {
            justify-content: flex-end;
        }
        
        .message-content {
            max-width: 70%;
            padding: 12px 18px;
            border-radius: 18px;
            line-height: 1.5;
            white-space: pre-wrap;
            word-wrap: break-word;
        }
        
        .user .message-content {
            background: #e94560;
            color: white;
            border-bottom-right-radius: 4px;
        }
        
        .assistant .message-content {
            background: #0f3460;
            color: #e0e0e0;
            border: 1px solid #533483;
            border-bottom-left-radius: 4px;
        }
        
        .input-area {
            padding: 20px 30px;
            background: #1a1a2e;
            border-top: 1px solid #16213e;
            display: flex;
            gap: 10px;
        }
        
        #message-input {
            flex: 1;
            padding: 12px;
            border: 1px solid #533483;
            border-radius: 10px;
            font-size: 14px;
            resize: none;
            font-family: inherit;
            background: #16213e;
            color: white;
        }
        
        #message-input::placeholder {
            color: #888;
        }
        
        #send-btn {
            padding: 12px 24px;
            font-size: 16px;
        }
        
        .status {
            padding: 10px 30px;
            background: #0f3460;
            color: #e94560;
            font-size: 12px;
            border-top: 1px solid #16213e;
        }
        
        .typing-indicator {
            display: inline-block;
            padding: 12px 18px;
            background: #0f3460;
            border: 1px solid #533483;
            border-radius: 18px;
            border-bottom-left-radius: 4px;
        }
        
        .typing-indicator span {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #e94560;
            margin: 0 2px;
            animation: typing 1.4s infinite;
        }
        
        .typing-indicator span:nth-child(2) { animation-delay: 0.2s; }
        .typing-indicator span:nth-child(3) { animation-delay: 0.4s; }
        
        @keyframes typing {
            0%, 60%, 100% { transform: translateY(0); }
            30% { transform: translateY(-10px); }
        }
        
        .info-box {
            background: #0f3460;
            padding: 15px;
            border-radius: 10px;
            margin-top: 10px;
            font-size: 12px;
            color: #aaa;
            border-left: 3px solid #e94560;
        }
        
        /* code blocks and inline code in answers */
        .message-content pre {
            background: #0b1730;
            padding: 10px 12px;
            border-radius: 8px;
            overflow-x: auto;
            margin: 6px 0;
            white-space: pre;
        }
        
        .message-content code {
            font-family: Consolas, 'Courier New', monospace;
            font-size: 13px;
        }
        
        .message-content :not(pre) > code {
            background: #0b1730;
            padding: 1px 5px;
            border-radius: 4px;
        }
        
        /* the model's thinking, folded away by default */
        details.thinking {
            color: #aaa;
            font-size: 13px;
            margin-bottom: 8px;
        }
        
        details.thinking summary {
            cursor: pointer;
        }
        
        details.thinking div {
            border-left: 2px solid #533483;
            padding-left: 8px;
            margin-top: 6px;
        }
        
        .message.error .message-content {
            border-color: #dc2626;
            color: #fca5a5;
        }
        
        .note {
            color: #aaa;
            font-size: 12px;
        }
        
        input[type="checkbox"] {
            width: 16px;
            height: 16px;
            padding: 0;
        }
        
        button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            transform: none;
        }
        
        #stop-btn {
            display: none;
            background: #555;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🤖 Local AI Assistant</h1>
            <p>Fully Offline • Multiple Models • Real-time Streaming</p>
        </div>
        
        <div class="controls">
            <div class="control-group">
                <label>Model:</label>
                <select id="model-select" {% if not models %}disabled{% endif %}>
                    {% for model in models %}
                    <option value="{{ model }}" {% if model == current_model %}selected{% endif %}>{{ model }}</option>
                    {% endfor %}
                </select>
            </div>
            
            <div class="control-group">
                <label>Temperature:</label>
                <input type="range" id="temperature" min="0" max="1" step="0.05" value="0.7">
                <span id="temp-value" style="color:white;">0.70</span>
            </div>
            
            <div class="control-group">
                <label>Max Tokens:</label>
                <input type="number" id="max-tokens" min="50" max="{{ max_tokens_limit }}" value="300" step="50">
            </div>
            
            <div class="control-group" title="Only for models that can think before answering">
                <label for="think">Think first:</label>
                <input type="checkbox" id="think" disabled>
            </div>
            
            <button id="benchmark-btn">Benchmark</button>
            <button id="clear-btn" class="danger"> Clear</button>
        </div>
        
        <div class="chat-container" id="chat-container">
            <div class="message assistant">
                <!-- normal white-space: this message is HTML, so its indentation must not show -->
                <div class="message-content" style="white-space: normal;">
                    Hello! I'm your local AI assistant.<br><br>
                    <strong>Note about weather questions:</strong> I run entirely offline, so I don't have access to real-time weather data. I can help with general information, coding, creative writing, reasoning, and more!<br><br>
                    Try asking me about:
                    <ul style="margin-top: 8px;">
                        <li>Science facts (speed of light, gravity, etc.)</li>
                        <li>Code examples</li>
                        <li>Creative writing</li>
                        <li>Problem solving</li>
                    </ul>
                </div>
            </div>
        </div>
        
        <div class="input-area">
            <textarea id="message-input" rows="2" placeholder="Type your message here..."></textarea>
            <button id="send-btn">Send</button>
            <button id="stop-btn">Stop</button>
        </div>
        
        <div class="status" id="status">
            {% if startup_error %}{{ startup_error }}{% else %}Loading {{ current_model }}...{% endif %}
        </div>
    </div>
    
    <script>
        const MODELS = {{ models|tojson }};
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
        
        // ---------- showing messages ----------
        
        function escapeHtml(text) {
            return text.replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
        }
        
        // A small, safe Markdown subset: ``` code blocks, `inline code` and **bold**.
        // Everything is escaped first, so the model's text can never become HTML.
        function renderMarkdown(text) {
            const parts = text.split('```');
            return parts.map((part, i) => {
                if (i % 2 === 1) {
                    // inside a code block: drop the language name on the first line
                    const code = part.replace(/^[\w+-]*\n/, '');
                    return '<pre><code>' + escapeHtml(code) + '</code></pre>';
                }
                // the line breaks next to a code block are already shown by the block itself
                if (i > 0) part = part.replace(/^\n/, '');
                if (i < parts.length - 1) part = part.replace(/\n$/, '');
                return escapeHtml(part)
                    .replace(/`([^`\n]+)`/g, '<code>$1</code>')
                    .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
            }).join('');
        }
        
        function addMessage(text, role) {
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${role}`;
            const contentDiv = document.createElement('div');
            contentDiv.className = 'message-content';
            contentDiv.textContent = text;
            messageDiv.appendChild(contentDiv);
            chatContainer.appendChild(messageDiv);
            scrollToBottom();
            return contentDiv;
        }
        
        function addTypingIndicator() {
            const typingDiv = document.createElement('div');
            typingDiv.className = 'message assistant';
            typingDiv.innerHTML = `
                <div class="typing-indicator">
                    <span></span><span></span><span></span>
                </div>
            `;
            chatContainer.appendChild(typingDiv);
            scrollToBottom();
            return typingDiv;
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
            
            addMessage(message, 'user');
            messageInput.value = '';
            history.push({role: 'user', content: message});
            
            setBusy(true);
            sendBtn.style.display = 'none';
            stopBtn.style.display = 'inline-block';
            controller = new AbortController();
            
            const model = modelSelect.value;
            const typing = addTypingIndicator();
            let bubble = null, thinkingDiv = null, answerDiv = null;
            let answer = '', thinking = '', stats = null, failed = false, stopped = false;
            
            function ensureBubble() {
                if (bubble) return;
                typing.remove();
                bubble = addMessage('', 'assistant');
                answerDiv = document.createElement('div');
                bubble.appendChild(answerDiv);
            }
            
            setStatus(`Generating | Model: ${model}`);
            try {
                const response = await postJson('/chat', {
                    model: model,
                    messages: history.slice(-CONTEXT_MESSAGES),
                    temperature: parseFloat(temperatureSlider.value),
                    max_tokens: parseInt(maxTokensInput.value) || 300,
                    think: thinkBox.checked
                }, controller.signal);
                
                await readEvents(response, event => {
                    if (event.type === 'thinking') {
                        ensureBubble();
                        if (!thinkingDiv) {
                            const details = document.createElement('details');
                            details.className = 'thinking';
                            details.innerHTML = '<summary>Thinking</summary>';
                            thinkingDiv = document.createElement('div');
                            details.appendChild(thinkingDiv);
                            bubble.insertBefore(details, answerDiv);
                        }
                        thinking += event.text;
                        thinkingDiv.textContent = thinking;
                    } else if (event.type === 'text') {
                        ensureBubble();
                        answer += event.text;
                        answerDiv.innerHTML = renderMarkdown(answer);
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
                    typing.remove();
                    if (bubble) bubble.parentElement.remove();
                    const errorDiv = addMessage('Error: ' + error.message, 'assistant');
                    errorDiv.parentElement.classList.add('error');
                    // forget the question, so sending it again doesn't repeat it
                    history.pop();
                }
            }
            
            if (!failed) {
                typing.remove();
                ensureBubble();
                let note = '';
                if (stopped) note = 'Stopped.';
                else if (stats && stats.done_reason === 'length')
                    note = answer ? 'Stopped at the Max Tokens limit.'
                                  : 'The model used all of Max Tokens while thinking. Raise Max Tokens or turn off Think first.';
                else if (!answer) note = '(The model gave an empty answer.)';
                if (note) {
                    const noteDiv = document.createElement('div');
                    noteDiv.className = 'note';
                    noteDiv.textContent = note;
                    bubble.appendChild(noteDiv);
                }
                if (answer) history.push({role: 'assistant', content: answer});
                else history.pop();   // no answer: drop the question so the turns stay paired
                
                if (stats && stats.tokens_per_second)
                    setStatus(`Ready | Model: ${model} | last answer: ${stats.tokens_generated} tokens at ${stats.tokens_per_second} tok/s`);
                else
                    setStatus(`Ready | Model: ${model}`);
            } else {
                setStatus(`Ready | Model: ${model}`);
            }
            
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
        
        function clearChat() {
            if (busy) return;
            history = [];
            chatContainer.innerHTML = '';
            addMessage('Conversation cleared. How can I help you?', 'assistant');
            setStatus(`Ready | Model: ${modelSelect.value}`);
        }
        
        // Loads the chosen model into memory now, so the first message doesn't wait for it
        async function loadModel() {
            const model = modelSelect.value;
            if (!model) return;
            setBusy(true);
            setStatus(`Loading ${model}...`);
            try {
                const data = await (await postJson('/load', {model: model})).json();
                thinkBox.disabled = !data.can_think;
                if (!data.can_think) thinkBox.checked = false;
                setStatus(`Ready | Model: ${model} | loaded in ${data.seconds} s`);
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
                addMessage(`Benchmark results for ${model}:\n` +
                    `- Tokens/second: ${data.tokens_per_second}\n` +
                    `- Time to first token: ${data.time_to_first_token_ms} ms\n` +
                    `- Total time: ${data.total_time_seconds} s\n` +
                    `- Tokens generated: ${data.tokens_generated}\n` +
                    `- Model loading before the test: ${data.load_seconds} s (not counted above)`, 'assistant');
                setStatus(`Ready | Model: ${model} | benchmark: ${data.tokens_per_second} tok/s`);
            } catch (error) {
                setStatus(`Benchmark failed: ${error.message}`);
            }
            setBusy(false);
        }
        
        sendBtn.addEventListener('click', sendMessage);
        stopBtn.addEventListener('click', stopReply);
        messageInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        });
        clearBtn.addEventListener('click', clearChat);
        modelSelect.addEventListener('change', loadModel);
        benchmarkBtn.addEventListener('click', runBenchmark);
        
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
    print(f"Ollama: {ollama.OLLAMA_URL}")
    print("\nPress Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    app.run(host=host, port=port, threaded=True)
