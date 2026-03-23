FROM python:3.10-slim

WORKDIR /app

COPY pyproject.toml uv.lock* ./

RUN pip install --no-cache-dir fastapi uvicorn httpx python-dotenv

COPY main.py .
COPY main_agent.py .
COPY case_data/ ./case_data/
COPY static/ ./static/

EXPOSE 8000

CMD ["uvicorn", "main_agent:app", "--host", "0.0.0.0", "--port", "8000"]
