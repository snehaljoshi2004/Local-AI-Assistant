# Small CPU image for the web chat. Locally it talks to Ollama on the host
# computer; with GROQ_API_KEY set (hosted demo) it uses Groq instead.
#
#   docker compose -f app/docker-compose.yml up --build
#
# Built from the app/ folder; the tests and the evaluation are not included.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

WORKDIR /app

# Packages first, so changing the code does not reinstall them. pip runs as root
# on purpose (the image only holds this app); the app itself runs as appuser.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY ollama_client.py web_ui.py agent.py mcp_server.py ./

# Run as a normal user, not root. The app writes no files, so no folders are needed.
RUN useradd --create-home --uid 1000 appuser
USER appuser

ENV HOST=0.0.0.0 \
    PORT=5000 \
    OLLAMA_URL=http://host.docker.internal:11434
EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

# One process with threads: replies stream for a long time, and one process keeps
# memory low (one MCP server). Gunicorn listens on 0.0.0.0:$PORT by itself, so a
# hosting platform that sets its own PORT is followed.
CMD ["gunicorn", "--worker-class", "gthread", "--workers", "1", "--threads", "8", \
     "--timeout", "120", "--access-logfile", "-", "web_ui:app"]
