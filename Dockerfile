# syntax=docker/dockerfile:1

# ---------- build ----------
FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.9.7 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies resolve from these two files alone, so this layer is cached
# until a dependency actually changes. Copying source first would reinstall the
# whole environment on every edit.
COPY pyproject.toml uv.lock* ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-install-project --no-dev

# ---------- runtime ----------
FROM python:3.11-slim AS runtime

# Lambda Web Adapter. Native Lambda response streaming exists only in the
# Node.js managed runtimes, so a Python ASGI app reaches it through the adapter
# or not at all. The binary sits in /opt/extensions and is only ever executed
# by the Lambda runtime, so this one image still runs unchanged on ECS: outside
# Lambda the extension is never invoked and the CMD below serves directly.
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:1.1.0 /lambda-adapter /opt/extensions/lambda-adapter

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    PORT=8080

# Without RESPONSE_STREAM the adapter buffers the whole response and SSE dies.
# This is the single setting most easily forgotten. A Lambda function
# environment variable overrides it, so Terraform can still change it per
# environment without rebuilding the image.
ENV AWS_LWA_INVOKE_MODE=RESPONSE_STREAM

# The adapter's default readiness probe is GET / and this app has no route
# there. Point it at one that exists.
ENV AWS_LWA_READINESS_CHECK_PATH=/health

# Non-root. Enterprise image scanners fail root containers, and this is a
# portfolio piece that such a scanner may well be pointed at.
RUN groupadd --system app && useradd --system --gid app --home /app app

WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app app/ ./app/

USER app
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8080/health').status==200 else 1)"

# One worker: the process is async and IO-bound on model calls, so extra
# workers would multiply memory without adding throughput. Horizontal scaling
# is the platform's job, which the stateless design allows.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--timeout-graceful-shutdown", "30"]
