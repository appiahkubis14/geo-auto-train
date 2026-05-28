FROM python:3.11-slim AS builder
WORKDIR /app
RUN pip install --no-cache-dir poetry==1.7.1
COPY pyproject.toml poetry.lock* ./
RUN poetry config virtualenvs.in-project true && poetry install --only main --no-root --no-interaction
COPY geo_auto_train/ ./geo_auto_train/
RUN poetry install --only-root --no-interaction
FROM python:3.11-slim AS runtime
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/geo_auto_train /app/geo_auto_train
ENV PATH="/app/.venv/bin:$PATH"
ENTRYPOINT ["geo-auto-train"]
CMD ["--help"]
