#!/bin/sh
# Independent services, volumes, bucket, test database schema and browser sessions.
set -eu
export COMPOSE_PROJECT_NAME="vp-test-$(python3 -c 'import uuid; print(uuid.uuid4().hex[:12])')"
export VP_LOCAL_PASSWORD="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
export VP_POSTGRES_PORT=0 VP_OBJECT_PORT=0
cleanup() { docker compose down --volumes --remove-orphans; }
trap cleanup EXIT
docker compose up -d --wait
VP_POSTGRES_PORT=$(docker compose port postgres 5432 | cut -d: -f2)
VP_OBJECT_PORT=$(docker compose port objects 9000 | cut -d: -f2)
. ./scripts/local-env.sh
export VP_INTEGRATION=1
uv run --locked pytest "$@"
