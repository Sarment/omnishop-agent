FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY pyproject.toml pytest.ini README.md README.zh.md ./
COPY src ./src
COPY demo_data ./demo_data
COPY configs ./configs

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e . && \
    python demo_data/build_demo_indexes.py

EXPOSE 8080
CMD ["python", "-m", "omnishop.server", "--mode", "demo", "--mock", "--host", "0.0.0.0", "--port", "8080"]
