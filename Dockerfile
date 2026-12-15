# Agent Orchestrator: dashboard + API, with Redis checkpoints.
# Built in two stages so the runtime image has no compilers or build cache.

FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# Wheels for the package and its dependencies. Document search ([rag]) is left out: its
# embedding model makes the image several hundred MB bigger. Add it here if you need it.
RUN pip wheel --no-cache-dir --wheel-dir /wheels ".[web,redis,gemini]"

FROM python:3.12-slim
LABEL org.opencontainers.image.title="agent-orchestrator" \
      org.opencontainers.image.authors="Azeem Khan <connect.azeemkhan@gmail.com>" \
      org.opencontainers.image.licenses="MIT"
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels

# Run as a normal user. The workspace and memory folders are created here so the Docker volumes
# mounted on them inherit this owner and the app can write into them.
RUN useradd --create-home --uid 10001 app && mkdir /home/app/workspace /home/app/.memory \
    && chown app:app /home/app/workspace /home/app/.memory
USER app
WORKDIR /home/app

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=4s --start-period=15s --retries=5 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3).status != 200)"]
CMD ["orchestrator", "serve", "--host", "0.0.0.0", "--port", "8000"]
