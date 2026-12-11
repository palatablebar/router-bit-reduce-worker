FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

COPY src /app/src
COPY tests /app/tests
COPY docs /app/docs
COPY pyproject.toml /app/pyproject.toml
COPY README.md /app/README.md

EXPOSE 8000

CMD ["python3", "-m", "router_bit_reduce.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
