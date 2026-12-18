#!/bin/sh
set -eu

cd "$(dirname "$0")"
sh deploy/documents/init-env.sh
docker compose --project-directory deploy/documents up -d --wait
exec uv run --locked --extra documents --extra openai \
  --env-file deploy/documents/.env --env-file .env \
  python main.py "$@"
