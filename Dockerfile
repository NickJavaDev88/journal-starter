FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.14 /uv /usr/local/bin/uv

WORKDIR /app

# 先安裝相依套件，讓這一層可以被快取
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY api ./api

# 以非 root 使用者執行
RUN useradd --system --no-create-home app
USER app

# Cloud Run 透過 PORT 指定監聽埠
CMD ["sh", "-c", "exec /app/.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
