FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY src ./src
COPY tests ./tests
COPY config ./config
COPY docs ./docs
COPY README.md pyproject.toml requirements.txt ./

EXPOSE 8080

CMD ["python3", "-m", "gondola_pad_rec", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/tmp/gondola_pad_ledger.sqlite3"]
