FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY callbrace ./callbrace

RUN pip install --no-cache-dir . && \
    useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin callbrace

USER callbrace

EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/_callbrace/health', timeout=3)" || exit 1

ENTRYPOINT ["callbrace"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8787", "--upstream", "http://host.docker.internal:11434"]
