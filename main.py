import os
import glob
import logging
from datetime import datetime
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(
    filename="app.log",
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    encoding="utf-8",
)
logger = logging.getLogger(__name__)

# Load .env file
from dotenv import load_dotenv
load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "anthropic/claude-sonnet-4-6"

SYSTEM_PROMPT_PATH = os.getenv(
    "SYSTEM_PROMPT_PATH",
    "/app/case_data/context/system_prompt_v3.md",
)


def load_system_prompt() -> str:
    """Load system prompt from a markdown file."""
    try:
        with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error("Failed to load system prompt from %s: %s", SYSTEM_PROMPT_PATH, e)
        return "Ты — AI-ассистент стратегических решений для BigTechGroup."


SYSTEM_PROMPT = load_system_prompt()

app = FastAPI(title="AI Strategic Assistant", docs_url="/docs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


async def call_llm(user_message: str) -> str:
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        "max_tokens": 4096,
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(OPENROUTER_URL, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    return data["choices"][0]["message"]["content"]


@app.post("/api/chat")
async def chat(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid JSON"})

    if not body or not isinstance(body, dict):
        return JSONResponse(status_code=400, content={"error": "Request body must be a JSON object"})

    user_message = None

    if "message" in body:
        user_message = body["message"]
    elif "query" in body:
        user_message = body["query"]
    elif "messages" in body:
        msgs = body["messages"]
        if isinstance(msgs, list) and len(msgs) > 0:
            last = msgs[-1]
            if isinstance(last, dict) and "content" in last:
                user_message = last["content"]

    if user_message is None:
        return JSONResponse(
            status_code=422,
            content={"error": "Missing required field: 'message', 'query', or 'messages'"},
        )

    if not isinstance(user_message, str):
        return JSONResponse(status_code=400, content={"error": "Message must be a string"})

    if not user_message.strip():
        return JSONResponse(status_code=400, content={"error": "Message cannot be empty"})

    try:
        response_text = await call_llm(user_message)
    except Exception as e:
        logger.error("QUESTION: %s | ERROR: %s", user_message, str(e))
        return JSONResponse(status_code=502, content={"error": f"LLM error: {str(e)}"})

    logger.info("QUESTION: %s | ANSWER: %s", user_message, response_text)
    return {"response": response_text}


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


HTML_PAGE = """<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Strategic Assistant</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }

        :root {
            --bg: #0f0f13;
            --surface: #1a1a24;
            --surface-hover: #22222e;
            --border: #2a2a3a;
            --primary: #6366f1;
            --primary-hover: #818cf8;
            --text: #e2e2e8;
            --text-muted: #8888a0;
            --user-bg: #2d2b55;
            --assistant-bg: #1e1e2e;
            --accent: #a78bfa;
        }

        body {
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            background: var(--bg);
            color: var(--text);
            height: 100vh;
            display: flex;
            flex-direction: column;
        }

        header {
            background: var(--surface);
            border-bottom: 1px solid var(--border);
            padding: 16px 24px;
            display: flex;
            align-items: center;
            gap: 12px;
            flex-shrink: 0;
        }

        .logo {
            width: 40px;
            height: 40px;
            background: linear-gradient(135deg, var(--primary), var(--accent));
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
            font-weight: 700;
            color: white;
        }

        .header-text h1 {
            font-size: 18px;
            font-weight: 600;
            color: var(--text);
        }

        .header-text p {
            font-size: 12px;
            color: var(--text-muted);
        }

        .status-badge {
            margin-left: auto;
            display: flex;
            align-items: center;
            gap: 6px;
            padding: 6px 12px;
            background: rgba(34, 197, 94, 0.1);
            border: 1px solid rgba(34, 197, 94, 0.2);
            border-radius: 20px;
            font-size: 12px;
            color: #4ade80;
        }

        .status-dot {
            width: 6px;
            height: 6px;
            background: #4ade80;
            border-radius: 50%;
            animation: pulse 2s infinite;
        }

        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }

        .chat-container {
            flex: 1;
            overflow-y: auto;
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }

        .welcome {
            text-align: center;
            padding: 60px 20px;
            max-width: 600px;
            margin: auto;
        }

        .welcome h2 {
            font-size: 28px;
            font-weight: 700;
            margin-bottom: 12px;
            background: linear-gradient(135deg, var(--primary), var(--accent));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .welcome p {
            color: var(--text-muted);
            font-size: 15px;
            line-height: 1.6;
            margin-bottom: 24px;
        }

        .suggestions {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            max-width: 500px;
            margin: 0 auto;
        }

        .suggestion {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 14px 16px;
            font-size: 13px;
            color: var(--text-muted);
            cursor: pointer;
            transition: all 0.2s;
            text-align: left;
        }

        .suggestion:hover {
            background: var(--surface-hover);
            border-color: var(--primary);
            color: var(--text);
        }

        .message {
            display: flex;
            gap: 12px;
            max-width: 800px;
            width: 100%;
            margin: 0 auto;
            animation: fadeIn 0.3s ease;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .message.user { flex-direction: row-reverse; }

        .avatar {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 14px;
            font-weight: 600;
            flex-shrink: 0;
        }

        .message.user .avatar {
            background: var(--user-bg);
            color: var(--accent);
        }

        .message.assistant .avatar {
            background: linear-gradient(135deg, var(--primary), var(--accent));
            color: white;
        }

        .bubble {
            padding: 14px 18px;
            border-radius: 16px;
            line-height: 1.6;
            font-size: 14px;
            max-width: 70%;
        }

        .message.user .bubble {
            background: var(--user-bg);
            border-bottom-right-radius: 4px;
        }

        .message.assistant .bubble {
            background: var(--assistant-bg);
            border: 1px solid var(--border);
            border-bottom-left-radius: 4px;
        }

        .typing {
            display: flex;
            gap: 4px;
            padding: 8px 0;
        }

        .typing span {
            width: 7px;
            height: 7px;
            background: var(--text-muted);
            border-radius: 50%;
            animation: typing 1.4s infinite;
        }

        .typing span:nth-child(2) { animation-delay: 0.2s; }
        .typing span:nth-child(3) { animation-delay: 0.4s; }

        @keyframes typing {
            0%, 60%, 100% { transform: translateY(0); opacity: 0.4; }
            30% { transform: translateY(-8px); opacity: 1; }
        }

        .input-area {
            padding: 16px 24px 24px;
            background: var(--bg);
            flex-shrink: 0;
        }

        .input-wrapper {
            max-width: 800px;
            margin: 0 auto;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 16px;
            display: flex;
            align-items: flex-end;
            padding: 8px;
            transition: border-color 0.2s;
        }

        .input-wrapper:focus-within {
            border-color: var(--primary);
        }

        textarea {
            flex: 1;
            background: transparent;
            border: none;
            outline: none;
            color: var(--text);
            font-family: inherit;
            font-size: 14px;
            padding: 8px 12px;
            resize: none;
            max-height: 120px;
            line-height: 1.5;
        }

        textarea::placeholder { color: var(--text-muted); }

        .send-btn {
            width: 40px;
            height: 40px;
            background: var(--primary);
            border: none;
            border-radius: 12px;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: background 0.2s;
            flex-shrink: 0;
        }

        .send-btn:hover { background: var(--primary-hover); }
        .send-btn:disabled { opacity: 0.4; cursor: not-allowed; }

        .send-btn svg {
            width: 18px;
            height: 18px;
            fill: white;
        }

        .chat-container::-webkit-scrollbar { width: 6px; }
        .chat-container::-webkit-scrollbar-track { background: transparent; }
        .chat-container::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
    </style>
</head>
<body>
    <header>
        <div class="logo">AI</div>
        <div class="header-text">
            <h1>AI Strategic Assistant</h1>
            <p>BigTechGroup &mdash; CAITO Decision Support</p>
        </div>
        <div class="status-badge">
            <div class="status-dot"></div>
            Online
        </div>
    </header>

    <div class="chat-container" id="chat">
        <div class="welcome" id="welcome">
            <h2>AI-ассистент стратегических решений</h2>
            <p>Помогаю анализировать управленческие решения с учётом метрик, ограничений и конфликтующих интересов стейкхолдеров BigTechGroup.</p>
            <div class="suggestions">
                <div class="suggestion" onclick="askSuggestion(this)">Стоит ли масштабировать AI-персонализацию сейчас?</div>
                <div class="suggestion" onclick="askSuggestion(this)">Какие риски при урезании CAPEX на 30%?</div>
                <div class="suggestion" onclick="askSuggestion(this)">Как деградация модели влияет на выручку?</div>
                <div class="suggestion" onclick="askSuggestion(this)">Какой компромисс между CEO и CFO возможен?</div>
            </div>
        </div>
    </div>

    <div class="input-area">
        <div class="input-wrapper">
            <textarea id="input" rows="1" placeholder="Задайте вопрос о стратегии BigTechGroup..."
                      oninput="autoResize(this)" onkeydown="handleKey(event)"></textarea>
            <button class="send-btn" id="sendBtn" onclick="sendMessage()">
                <svg viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>
            </button>
        </div>
    </div>

    <script>
        const chat = document.getElementById('chat');
        const input = document.getElementById('input');
        const sendBtn = document.getElementById('sendBtn');
        const welcome = document.getElementById('welcome');
        let isLoading = false;

        function autoResize(el) {
            el.style.height = 'auto';
            el.style.height = Math.min(el.scrollHeight, 120) + 'px';
        }

        function handleKey(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        }

        function askSuggestion(el) {
            input.value = el.textContent;
            sendMessage();
        }

        function addMessage(text, role) {
            if (welcome) welcome.style.display = 'none';

            const div = document.createElement('div');
            div.className = 'message ' + role;

            const avatar = document.createElement('div');
            avatar.className = 'avatar';
            avatar.textContent = role === 'user' ? 'Вы' : 'AI';

            const bubble = document.createElement('div');
            bubble.className = 'bubble';
            bubble.textContent = text;

            div.appendChild(avatar);
            div.appendChild(bubble);
            chat.appendChild(div);
            chat.scrollTop = chat.scrollHeight;
            return div;
        }

        function addTyping() {
            if (welcome) welcome.style.display = 'none';

            const div = document.createElement('div');
            div.className = 'message assistant';
            div.id = 'typing';

            const avatar = document.createElement('div');
            avatar.className = 'avatar';
            avatar.textContent = 'AI';

            const bubble = document.createElement('div');
            bubble.className = 'bubble';
            bubble.innerHTML = '<div class="typing"><span></span><span></span><span></span></div>';

            div.appendChild(avatar);
            div.appendChild(bubble);
            chat.appendChild(div);
            chat.scrollTop = chat.scrollHeight;
        }

        function removeTyping() {
            const el = document.getElementById('typing');
            if (el) el.remove();
        }

        async function sendMessage() {
            const text = input.value.trim();
            if (!text || isLoading) return;

            isLoading = true;
            sendBtn.disabled = true;
            input.value = '';
            input.style.height = 'auto';

            addMessage(text, 'user');
            addTyping();

            try {
                const res = await fetch('/api/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message: text })
                });
                const data = await res.json();
                removeTyping();

                if (res.ok) {
                    addMessage(data.response || data.answer || data.message || data.content || data.text || 'Нет ответа', 'assistant');
                } else {
                    addMessage('Ошибка: ' + (data.error || 'Неизвестная ошибка'), 'assistant');
                }
            } catch (err) {
                removeTyping();
                addMessage('Ошибка соединения с сервером', 'assistant');
            }

            isLoading = false;
            sendBtn.disabled = false;
            input.focus();
        }
    </script>
</body>
</html>"""
