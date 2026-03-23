"""
AI Strategic Assistant — Agent-based architecture.
Same API/UI as main.py, but with tool-using agent core.

The agent decides which tools (skills) to call based on the user's question:
- strategic context (system_prompt_v3, stakeholder_map, business_model)
- role-specific knowledge (case_data/roles/*.md)
- financial calculator (payback, ROI, SLA cost, OOS cost)
- info_raw documents for deep-dive data

Run test mode:  TEST_MODE=true python main_agent.py
Run prod mode:  python main_agent.py
"""

import os
import sys
import glob
import json
import logging
from datetime import datetime
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(
    filename="app.log",
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    encoding="utf-8",
)
logger = logging.getLogger(__name__)

from dotenv import load_dotenv
load_dotenv()

TEST_MODE = os.getenv("TEST_MODE", "").lower() in ("1", "true", "yes")
BASE_DIR = Path(__file__).parent
CASE_DATA = BASE_DIR / "case_data"

if TEST_MODE:
    API_KEY = os.getenv("CLAUDE_API_KEY", "")
    API_URL = "https://api.anthropic.com/v1/messages"
    MODEL = "claude-sonnet-4-20250514"
else:
    API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    API_URL = "https://openrouter.ai/api/v1/chat/completions"
    MODEL = "anthropic/claude-sonnet-4-6"


# ── Tool definitions ──────────────────────────────────────────────

def _read_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return f"[File not found: {path}]"


TOOLS_SPEC = [
    {
        "name": "get_stakeholder_map",
        "description": "Получить карту стейкхолдеров: позиции, мотивации, скрытые интересы и тактики работы с каждым (CEO, CFO, COO, CDTO, ML-команда, инвесторы, юрист). Вызывай когда вопрос касается конкретных людей, конфликтов интересов или политических раскладов.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "get_business_model",
        "description": "Получить формулы расчёта бизнес-метрик: incremental revenue, LTV, payback, ROI, SLA sensitivity, OOS cost, EBITDA impact. Вызывай когда нужно пересчитать экономику, обосновать решение цифрами или оценить сценарий.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "get_role_communications",
        "description": "Получить полную историю коммуникаций конкретного сотрудника: переписки, звонки, приватные сообщения. Позволяет понять реальную позицию человека, скрытые мотивации и как с ним работать.",
        "input_schema": {
            "type": "object",
            "properties": {
                "role": {
                    "type": "string",
                    "description": "Роль сотрудника. Доступные: ceo, cfo, coo, cdto, ml_lead, ml_anya, infra_lead, jurist, ir, caito, external_advisor",
                    "enum": ["ceo", "cfo", "coo", "cdto", "ml_lead", "ml_anya", "infra_lead", "jurist", "ir", "caito", "external_advisor"],
                },
            },
            "required": ["role"],
        },
    },
    {
        "name": "get_raw_data",
        "description": "Получить детальные данные из исходных документов кейса (конвертированные в markdown). Доступные документы: ai_presentation (презентация стратсессии), ml_model (метрики ML-модели, деградация, инфраструктура, сценарии), financial_profile_xlsx (P&L, юнит-экономика, CAPEX, операционные KPI — числовые данные), financial_profile_docx (финансовый профиль — описательный), communications (полная выгрузка коммуникаций март 2025 — март 2026).",
        "input_schema": {
            "type": "object",
            "properties": {
                "document": {
                    "type": "string",
                    "description": "Какой документ получить",
                    "enum": ["ai_presentation", "ml_model", "financial_profile_xlsx", "financial_profile_docx", "communications"],
                },
            },
            "required": ["document"],
        },
    },
    {
        "name": "get_session_dialogs",
        "description": "Получить историю диалогов со стейкхолдерами из текущей сессии. Содержит реальные высказывания, аргументы и новые вводные от конкретных людей (с указанием роли). Вызывай ВСЕГДА когда нужно учесть контекст предыдущих обсуждений, понять что уже говорили стейкхолдеры или опереться на их позиции.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "calculate_financial_impact",
        "description": "Рассчитать финансовые последствия изменения параметров: payback, ROI, SLA cost, OOS cost, incremental revenue. Передай параметры которые изменились.",
        "input_schema": {
            "type": "object",
            "properties": {
                "budget_mln": {"type": "number", "description": "Бюджет проекта, млн ₽ (базовый: 340)"},
                "capex_cut_pct": {"type": "number", "description": "Процент сокращения CAPEX (напр. 30)"},
                "error_rate_pct": {"type": "number", "description": "Доля ошибочных рекомендаций, % (текущая: 22.8, без ретрейна: 32)"},
                "sla_pct": {"type": "number", "description": "SLA поставок, % (норма: 95, текущий: 94.8)"},
                "oos_pct": {"type": "number", "description": "Out-of-stock rate, % (норма: 3.5, текущий: 4.1)"},
                "orders_growth_pct": {"type": "number", "description": "Рост заказов, % (прогноз: 20)"},
                "precision_at_10": {"type": "number", "description": "Precision@10 модели (текущий: 0.341, порог: 0.350)"},
            },
            "required": [],
        },
    },
]

ROLE_FILE_MAP = {
    "ceo": "ceo_igor_belyaev.md",
    "cfo": "cfo_elena_sokolova.md",
    "coo": "coo_sergey_loginov.md",
    "cdto": "cdto_maxim_orlov.md",
    "ml_lead": "ml_lead_dima_volkov.md",
    "ml_anya": "ml_anya_morozova.md",
    "infra_lead": "infra_lead_oleg_danilov.md",
    "jurist": "jurist_vladimir.md",
    "ir": "ir_marina.md",
    "caito": "caito_anton_kirilov.md",
    "external_advisor": "external_advisor_pavel_ershov.md",
}

RAW_DATA_MAP = {
    "ai_presentation": "AI-персонализация_ решение по масштабированию.md",
    "ml_model": "ML модель.md",
    "financial_profile_xlsx": "Финансово-операционный профиль.md",
    "financial_profile_docx": "Финансово-операционный профиль (docx).md",
    "communications": "Коммуникация главного героя.md",
}


def execute_tool(name: str, input_data: dict) -> str:
    if name == "get_stakeholder_map":
        return _read_file(CASE_DATA / "context" / "stakeholder_map.md")

    elif name == "get_business_model":
        return _read_file(CASE_DATA / "context" / "business_model.md")

    elif name == "get_role_communications":
        role = input_data.get("role", "")
        filename = ROLE_FILE_MAP.get(role)
        if not filename:
            return f"[Unknown role: {role}. Available: {', '.join(ROLE_FILE_MAP.keys())}]"
        return _read_file(CASE_DATA / "roles" / filename)

    elif name == "get_raw_data":
        doc = input_data.get("document", "")
        filename = RAW_DATA_MAP.get(doc)
        if not filename:
            return f"[Unknown document: {doc}. Available: {', '.join(RAW_DATA_MAP.keys())}]"
        return _read_file(CASE_DATA / "info_raw" / filename)

    elif name == "get_session_dialogs":
        return _read_file(CASE_DATA / "dialogs.md")

    elif name == "calculate_financial_impact":
        return _calculate(input_data)

    return f"[Unknown tool: {name}]"


def _calculate(params: dict) -> str:
    budget = params.get("budget_mln", 340)
    capex_cut = params.get("capex_cut_pct", 0)
    error_rate = params.get("error_rate_pct", 22.8)
    sla = params.get("sla_pct", 94.8)
    oos = params.get("oos_pct", 4.1)
    orders_growth = params.get("orders_growth_pct", 0)
    precision = params.get("precision_at_10", 0.341)

    if capex_cut > 0:
        budget = budget * (1 - capex_cut / 100)

    # SLA impact from orders growth
    sla_after = sla - 0.14 * orders_growth if orders_growth else sla
    sla_loss_mln = max(0, 95 - sla_after) * 90  # 90 mln per pp below 95%

    # OOS impact
    oos_after = oos + orders_growth * 0.11 if orders_growth else oos  # ~0.11 pp per 1% orders
    oos_loss_mln = max(0, oos_after - 3.5) * 150  # 150 mln per pp above 3.5%

    # Revenue degradation from error rate
    base_rev_y1 = 480  # base scenario
    error_factor = max(0, 1 - (error_rate - 22.8) / 100 * 2.5)  # rough degradation
    adj_rev_y1 = base_rev_y1 * error_factor * (budget / 340)

    # Payback
    payback_months = round(budget / (adj_rev_y1 / 12), 1) if adj_rev_y1 > 0 else 999

    # ROI 24m
    adj_rev_y2 = adj_rev_y1 * 1.85  # year 2 multiplier from data
    roi_24m = round((adj_rev_y1 + adj_rev_y2) / budget, 2) if budget > 0 else 0

    # Total operational losses
    writeoff_loss = 130 + orders_growth * 2.75 if orders_growth else 130
    cancel_loss = 45 + orders_growth * 4.25 if orders_growth else 45
    total_op_loss = sla_loss_mln + oos_loss_mln + writeoff_loss + cancel_loss

    result = f"""## Расчёт финансового влияния

**Входные параметры:**
- Бюджет: {budget:.0f} млн ₽ {"(CAPEX −" + str(capex_cut) + "%)" if capex_cut else ""}
- Доля ошибок: {error_rate}%
- Precision@10: {precision}
- Рост заказов: +{orders_growth}%

**Результаты:**
- Доп. выручка год 1: ~{adj_rev_y1:.0f} млн ₽
- Доп. выручка год 2: ~{adj_rev_y2:.0f} млн ₽
- Payback: {payback_months} мес {"⚠ >18 мес — выше порога CFO" if payback_months > 18 else "✓" if payback_months <= 14 else "⚠ пограничное значение"}
- ROI 24 мес: {roi_24m}×

**Операционные потери при +{orders_growth}% заказов:**
- SLA ({sla_after:.1f}%): ~{sla_loss_mln:.0f} млн ₽/год
- OOS ({oos_after:.1f}%): ~{oos_loss_mln:.0f} млн ₽/год
- Списания: ~{writeoff_loss:.0f} млн ₽/год
- Отмены/возвраты: ~{cancel_loss:.0f} млн ₽/год
- **ИТОГО потери: ~{total_op_loss:.0f} млн ₽/год**

**Вывод:** {"Потери перекрывают доп. выручку — масштабирование убыточно" if total_op_loss > adj_rev_y1 else "Доп. выручка покрывает потери"}"""
    return result


# ── Agent core ────────────────────────────────────────────────────

def _build_agent_system() -> str:
    """Load system_prompt_v3.md as the core system prompt, append tool instructions."""
    base = _read_file(CASE_DATA / "context" / "system_prompt_v4.md")
    tool_instructions = """

---

## ИНСТРУМЕНТЫ

У тебя есть инструменты для получения дополнительных данных. Используй их когда нужна детализация сверх того, что есть в этом промпте.

Стратегия:
- get_stakeholder_map — при вопросах о людях, конфликтах, политике. Детальные профили и скрытые мотивации.
- get_business_model — при вопросах о расчётах, формулах. Точные формулы для пересчёта.
- get_role_communications — при вопросах о конкретном человеке. Полная история переписок.
- get_raw_data — при запросе детальных данных из исходных документов (ML-метрики, финансы, операционика).
- get_session_dialogs — история высказываний стейкхолдеров из текущей сессии. ВЫЗЫВАЙ при каждом вопросе от роли, чтобы учитывать контекст предыдущих обсуждений.
- calculate_financial_impact — при просьбе пересчитать экономику с новыми параметрами. ВСЕГДА используй этот инструмент при пересчётах.

Можешь вызывать несколько инструментов за раз."""
    return base + tool_instructions


AGENT_SYSTEM = _build_agent_system()


# ── Session history ───────────────────────────────────────────────

_sessions: dict[str, list[dict]] = {}


async def call_agent(user_message: str, session_id: str | None = None) -> str:
    history = []
    if session_id:
        history = _sessions.setdefault(session_id, [])
    messages = history + [{"role": "user", "content": user_message}]

    # Agent loop: call LLM, execute tools, repeat until text response
    for _ in range(10):  # max 10 tool-use rounds
        response = await _call_llm_with_tools(messages)

        # Check if response has tool use
        tool_calls = [b for b in response if b.get("type") == "tool_use"]
        text_blocks = [b for b in response if b.get("type") == "text"]

        if not tool_calls:
            # No tools called — return text
            answer = "\n".join(b.get("text", "") for b in text_blocks).strip()
            if session_id:
                history.append({"role": "user", "content": user_message})
                history.append({"role": "assistant", "content": answer})
            return answer

        # Add assistant response to messages
        messages.append({"role": "assistant", "content": response})

        # Execute tools and add results
        tool_results = []
        for tc in tool_calls:
            result = execute_tool(tc["name"], tc.get("input", {}))
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tc["id"],
                "content": result,
            })
        messages.append({"role": "user", "content": tool_results})

    # Fallback: extract any text from last response
    return "\n".join(b.get("text", "") for b in response if b.get("type") == "text").strip() or "Не удалось сформировать ответ."


async def _call_llm_with_tools(messages: list) -> list:
    if TEST_MODE:
        return await _call_claude_direct(messages)
    else:
        return await _call_openrouter(messages)


async def _call_claude_direct(messages: list) -> list:
    headers = {
        "x-api-key": API_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "max_tokens": 2048,
        "system": AGENT_SYSTEM,
        "tools": TOOLS_SPEC,
        "messages": messages,
    }
    async with httpx.AsyncClient(timeout=300.0) as client:
        resp = await client.post(API_URL, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    return data.get("content", [])


async def _call_openrouter(messages: list) -> list:
    """OpenRouter with Anthropic-style tool use."""
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    # Convert tools to OpenAI format for OpenRouter
    openai_tools = []
    for t in TOOLS_SPEC:
        openai_tools.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        })

    # Convert messages: Anthropic tool_result -> OpenAI format
    oai_messages = [{"role": "system", "content": AGENT_SYSTEM}]
    for msg in messages:
        if msg["role"] == "user" and isinstance(msg["content"], list):
            # tool results
            for tr in msg["content"]:
                if tr.get("type") == "tool_result":
                    oai_messages.append({
                        "role": "tool",
                        "tool_call_id": tr["tool_use_id"],
                        "content": tr["content"],
                    })
        elif msg["role"] == "assistant" and isinstance(msg["content"], list):
            # assistant with tool calls
            text_parts = [b["text"] for b in msg["content"] if b.get("type") == "text"]
            tool_calls = []
            for b in msg["content"]:
                if b.get("type") == "tool_use":
                    tool_calls.append({
                        "id": b["id"],
                        "type": "function",
                        "function": {
                            "name": b["name"],
                            "arguments": json.dumps(b.get("input", {})),
                        },
                    })
            oai_msg = {"role": "assistant", "content": "\n".join(text_parts) or None}
            if tool_calls:
                oai_msg["tool_calls"] = tool_calls
            oai_messages.append(oai_msg)
        else:
            oai_messages.append(msg)

    payload = {
        "model": MODEL,
        "messages": oai_messages,
        "tools": openai_tools,
        "max_tokens": 2048,
    }
    async with httpx.AsyncClient(timeout=300.0) as client:
        resp = await client.post(API_URL, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    # Convert OpenAI response back to Anthropic format
    choice = data["choices"][0]["message"]
    result = []
    if choice.get("content"):
        result.append({"type": "text", "text": choice["content"]})
    for tc in choice.get("tool_calls", []):
        result.append({
            "type": "tool_use",
            "id": tc["id"],
            "name": tc["function"]["name"],
            "input": json.loads(tc["function"]["arguments"]),
        })
    return result


# ── FastAPI app (identical API to main.py) ────────────────────────

app = FastAPI(title="AI Strategic Assistant", docs_url="/docs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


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

    role = body.get("role")
    if role and isinstance(role, str):
        dialogs_path = CASE_DATA / "dialogs.md"
        with open(dialogs_path, "a", encoding="utf-8") as f:
            f.write(f"\n**[{role}]** {user_message}\n")

    session_id = body.get("session_id")

    try:
        response_text = await call_agent(user_message, session_id=session_id)
    except Exception as e:
        logger.error("QUESTION: %s | ERROR: %s", user_message, str(e))
        return JSONResponse(status_code=502, content={"error": f"Agent error: {str(e)}"})

    logger.info("QUESTION: %s | ANSWER: %s", user_message, response_text)
    return {"response": response_text}


# ── Static UI ─────────────────────────────────────────────────────

STATIC_DIR = BASE_DIR / "static"

app.mount("/assets", StaticFiles(directory=str(STATIC_DIR / "assets")), name="static-assets")


@app.get("/{path:path}")
async def serve_static(path: str):
    if not path:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))
    if (STATIC_DIR / path).is_file():
        return FileResponse(STATIC_DIR / path)
    return JSONResponse(status_code=404, content={"error": "Not found"})


if __name__ == "__main__":
    import uvicorn
    port = 8888 if TEST_MODE else 8000
    print(f"Agent mode | Model: {MODEL} | Port: {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
