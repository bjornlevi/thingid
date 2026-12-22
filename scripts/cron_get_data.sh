#!/usr/bin/env bash

set -euo pipefail

# Resolve repository root even when triggered from cron.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Optional virtualenv activation if present at .venv.
if [ -d "$REPO_ROOT/.venv/bin" ]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.venv/bin/activate"
fi

# Load settings like the web app does: THINGID_ENV_FILE if set, otherwise .env.
ENV_FILE=${THINGID_ENV_FILE:-"$REPO_ROOT/.env"}
if [ -f "$ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

# Write to the same database as the web app (THINGID_DB or DATABASE_URL) unless DB_PATH is set.
db_setting=${THINGID_DB:-${DATABASE_URL:-}}
case "$db_setting" in
  sqlite:///*) db_setting=${db_setting#sqlite:///} ;;
  *://*) echo "Unsupported database URL for get_data: $db_setting" >&2; exit 1 ;;
esac

PYTHON=${PYTHON:-python3}
DB_PATH=${DB_PATH:-${db_setting:-"$REPO_ROOT/data/althingi.db"}}
SCHEMA=${SCHEMA:-"$REPO_ROOT/schema_map.json"}
MODELS_DIR=${MODELS_DIR:-"$REPO_ROOT/app"}
LOG_DIR=${LOG_DIR:-"$REPO_ROOT/data/logs"}
# Seconds between requests; Althingi throttles (429 or empty 200 responses) at faster rates.
SLEEP=${SLEEP:-1}

mkdir -p "$(dirname "$DB_PATH")" "$LOG_DIR"

timestamp="$(date -Iseconds)"
{
  echo "[$timestamp] Running get_data..."
  "$PYTHON" scripts/get_data.py --db "$DB_PATH" --schema "$SCHEMA" --models-dir "$MODELS_DIR" --sleep "$SLEEP"
  echo "[$(date -Iseconds)] get_data finished"
} >> "$LOG_DIR/get_data.log" 2>&1
