# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.10.9 AS uv

FROM python:3.13-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
WORKDIR /build
COPY pyproject.toml uv.lock ./
COPY src/ src/
ARG VP_WITH_EXPLANATIONS=0
RUN if [ "$VP_WITH_EXPLANATIONS" = 1 ]; then \
      uv sync --locked --no-dev --no-editable --group service --group training; \
    else \
      uv sync --locked --no-dev --no-editable --group service; \
    fi

FROM python:3.13-slim AS runtime
ARG VP_GIT_COMMIT=unknown
LABEL org.opencontainers.image.revision=$VP_GIT_COMMIT
ENV PATH="/opt/venv/bin:$PATH" VP_IMAGE_VERSION=$VP_GIT_COMMIT \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4).close()"]
ENTRYPOINT ["vitrapulse-service"]
CMD ["api"]
