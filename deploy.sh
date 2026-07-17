#!/usr/bin/env bash
# Fix CRLF when uploaded from Windows (must run before set -euo pipefail).
if grep -q $'\r' "$0" 2>/dev/null; then
  sed -i 's/\r$//' "$0"
  exec bash "$0" "$@"
fi
set -euo pipefail

# One-click Ubuntu deployment for memoryService.
# Builds a wheel, installs it into an isolated venv, installs a systemd unit,
# starts the service, and waits for /health.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AI_ROOT="${AI_ROOT:-/opt/ai}"
APP_ROOT="${MEMORY_SERVICE_INSTALL:-$AI_ROOT/memory-service}"
SOURCE_DIR="${MEMORY_SERVICE_SOURCE_DIR:-$APP_ROOT/app}"
VENV_DIR="${MEMORY_SERVICE_VENV_DIR:-$APP_ROOT/venv}"
WHEEL_DIR="${MEMORY_SERVICE_WHEEL_DIR:-$APP_ROOT/wheels}"
DATA_DIR="${MEMORY_SERVICE_DATA_DIR:-$APP_ROOT/data}"
LOG_DIR="${MEMORY_SERVICE_LOG_DIR:-$APP_ROOT/logs}"
ENV_FILE="${MEMORY_SERVICE_ENV_FILE:-$APP_ROOT/memory-service.env}"

SERVICE_NAME="${MEMORY_SERVICE_SERVICE_NAME:-memory-service}"
SERVICE_USER="${MEMORY_SERVICE_SERVICE_USER:-memory-service}"
SERVICE_GROUP="${MEMORY_SERVICE_SERVICE_GROUP:-$SERVICE_USER}"
UNIT_FILE="/etc/systemd/system/${SERVICE_NAME}.service"

PYTHON_VERSION="${PYTHON_VERSION:-3.11.15}"
PYTHON_ROOT="${PYTHON_ROOT:-$AI_ROOT/python-${PYTHON_VERSION}}"
PYTHON_BIN="${PYTHON:-$PYTHON_ROOT/bin/python3.11}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}"
PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST:-mirrors.aliyun.com}"
PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-180}"
FORCE_VENV="${FORCE_VENV:-0}"

MEMORY_SERVICE_HOST="${MEMORY_SERVICE_HOST:-127.0.0.1}"
MEMORY_SERVICE_PORT="${MEMORY_SERVICE_PORT:-8096}"
HEALTH_URL="${MEMORY_SERVICE_HEALTH_URL:-http://127.0.0.1:${MEMORY_SERVICE_PORT}/health}"
HEALTH_RETRIES="${MEMORY_SERVICE_HEALTH_RETRIES:-60}"
HEALTH_INTERVAL="${MEMORY_SERVICE_HEALTH_INTERVAL:-2}"
HEALTH_STABLE_SUCCESSES="${MEMORY_SERVICE_HEALTH_STABLE_SUCCESSES:-3}"

log() { printf '[memory-service-deploy] %s\n' "$*"; }
die() { printf '[memory-service-deploy] ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<'USAGE'
Usage:
  sudo bash deploy.sh [command]

Commands:
  deploy      Build, install, configure, restart, and health-check (default)
  install     Build, install, and configure systemd without starting
  restart     Restart the installed service and health-check it
  stop        Stop the installed service
  status      Show systemd status and health
  health      Call the /health endpoint
  logs        Follow service stdout/stderr in real time (journalctl)
  logs-json   Follow structured memory call logs in real time

Runtime:
  application  /opt/ai/memory-service/app
  virtualenv   /opt/ai/memory-service/venv
  data         /opt/ai/memory-service/data
  logs         /opt/ai/memory-service/logs
  environment  /opt/ai/memory-service/memory-service.env

Configuration may be supplied in the source .env, an existing runtime env,
or exported before deployment. Existing runtime secrets are preserved.
USAGE
}

require_root() {
  [[ "$(id -u)" -eq 0 ]] || die "run as root: sudo bash $0 ${*:-deploy}"
}

resolve_python() {
  if [[ -x "$PYTHON_BIN" ]]; then
    return
  fi
  PYTHON_BIN="$(command -v python3.11 2>/dev/null || command -v python3 2>/dev/null || true)"
  [[ -n "$PYTHON_BIN" && -x "$PYTHON_BIN" ]] || die "Python 3.11+ not found; run public-service host-prep first"
  "$PYTHON_BIN" - <<'PY' || die "memoryService requires Python 3.11+"
import sys
raise SystemExit(0 if sys.version_info >= (3, 11) else 1)
PY
}

ensure_service_user() {
  if ! getent group "$SERVICE_GROUP" >/dev/null 2>&1; then
    groupadd --system "$SERVICE_GROUP"
  fi
  if ! id "$SERVICE_USER" >/dev/null 2>&1; then
    useradd --system --gid "$SERVICE_GROUP" --home-dir "$APP_ROOT" --shell /usr/sbin/nologin "$SERVICE_USER"
  fi
}

stage_source() {
  mkdir -p "$APP_ROOT"
  if [[ "$(readlink -f "$REPO_DIR")" == "$(readlink -f "$SOURCE_DIR" 2>/dev/null || echo "$SOURCE_DIR")" ]]; then
    log "source already staged at $SOURCE_DIR"
    return
  fi
  log "staging source: $REPO_DIR -> $SOURCE_DIR"
  rm -rf -- "$SOURCE_DIR"
  mkdir -p "$SOURCE_DIR"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a "$REPO_DIR/" "$SOURCE_DIR/" \
      --exclude .git --exclude .venv --exclude .env --exclude data --exclude out \
      --exclude __pycache__ --exclude '.pytest*'
  else
    cp -a "$REPO_DIR/." "$SOURCE_DIR/"
    rm -rf "$SOURCE_DIR/.git" "$SOURCE_DIR/.venv" "$SOURCE_DIR/.env" "$SOURCE_DIR/data" "$SOURCE_DIR/out"
    find "$SOURCE_DIR" -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
    find "$SOURCE_DIR" -maxdepth 1 -name '.pytest*' -exec rm -rf {} + 2>/dev/null || true
  fi
  chmod +x "$SOURCE_DIR/deploy.sh" "$SOURCE_DIR/cleanup.sh" 2>/dev/null || true
}

ensure_runtime_env() {
  local seed=""
  if [[ -f "$ENV_FILE" ]]; then
    seed="$ENV_FILE"
  elif [[ -f "$REPO_DIR/.env" ]]; then
    seed="$REPO_DIR/.env"
  elif [[ -f "$SOURCE_DIR/.env.example" ]]; then
    seed="$SOURCE_DIR/.env.example"
  fi

  ENV_FILE="$ENV_FILE" SEED_ENV="$seed" DATA_DIR="$DATA_DIR" LOG_DIR="$LOG_DIR" \
  MEMORY_SERVICE_HOST="$MEMORY_SERVICE_HOST" MEMORY_SERVICE_PORT="$MEMORY_SERVICE_PORT" \
    "$PYTHON_BIN" - <<'PY'
from __future__ import annotations

import os
from pathlib import Path

target = Path(os.environ["ENV_FILE"])
seed = Path(os.environ["SEED_ENV"]) if os.environ.get("SEED_ENV") else None
source = target if target.is_file() else seed
values: dict[str, str] = {}
order: list[str] = []

if source and source.is_file():
    for raw in source.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        values[key] = value
        if key not in order:
            order.append(key)

updates = {
    "MEMORY_SERVICE_HOST": os.environ["MEMORY_SERVICE_HOST"],
    "MEMORY_SERVICE_PORT": os.environ["MEMORY_SERVICE_PORT"],
    "MEMORY_SERVICE_DB_PATH": str(Path(os.environ["DATA_DIR"]) / "memory_service.sqlite3"),
    "MEMORY_SERVICE_LOG_DIR": os.environ["LOG_DIR"],
}
for key in (
    "AGENTARTS_MEMORY_SPACE_ID",
    "AGENTARTS_MEMORY_ENDPOINT",
    "HUAWEICLOUD_SDK_MEMORY_API_KEY",
    "MEMORY_SERVICE_MOCK_SPACE_MANAGEMENT",
    "MEMORY_SERVICE_MOCK_SPACE_PREFIX",
    "MEMORY_SERVICE_DEFAULT_ASSISTANT_ID",
    "MEMORY_SERVICE_AUTO_CREATE_SESSION",
    "MEMORY_SERVICE_CONTEXT_READ_TIMEOUT_SECONDS",
    "MEMORY_SERVICE_REQUEST_TIMEOUT_SECONDS",
    "MEMORY_SERVICE_ADD_MESSAGE_RETRY_COUNT",
    "MEMORY_SERVICE_ADD_MESSAGE_RETRY_INTERVAL_MS",
    "MEMORY_SERVICE_ADD_MESSAGE_ASYNC_WORKERS",
):
    value = os.environ.get(key)
    if value:
        updates[key] = value

for key, value in updates.items():
    values[key] = value
    if key not in order:
        order.append(key)

def quote(value: str) -> str:
    if "\n" in value or "\r" in value:
        raise SystemExit("environment values must not contain newlines")
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'

target.parent.mkdir(parents=True, exist_ok=True)
target.write_text("\n".join(f"{key}={quote(values[key])}" for key in order) + "\n", encoding="utf-8")
target.chmod(0o640)
print(f"runtime environment ready: {target} ({len(order)} keys)")
PY

  if grep -q '^HUAWEICLOUD_SDK_MEMORY_API_KEY="replace-with-local-secret"' "$ENV_FILE" 2>/dev/null; then
    log "WARN: AgentArts API key is still a placeholder; /health works but long-term memory calls will fail"
  fi
}

seed_existing_data() {
  local target_db="$DATA_DIR/memory_service.sqlite3"
  local source_db="$REPO_DIR/data/memory_service.sqlite3"
  if [[ ! -f "$target_db" && -f "$source_db" ]]; then
    log "seeding existing local memory database: $source_db -> $target_db"
    mkdir -p "$DATA_DIR"
    cp -a "$source_db" "$target_db"
    for suffix in -wal -shm; do
      if [[ -f "${source_db}${suffix}" ]]; then
        cp -a "${source_db}${suffix}" "${target_db}${suffix}"
      fi
    done
  fi
}

build_and_install() {
  if [[ "$FORCE_VENV" == "1" ]]; then
    rm -rf -- "$VENV_DIR"
  fi
  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    log "creating virtualenv: $VENV_DIR"
    "$PYTHON_BIN" -m venv --copies "$VENV_DIR"
  fi

  export PIP_INDEX_URL PIP_TRUSTED_HOST PIP_DEFAULT_TIMEOUT
  export PIP_DISABLE_PIP_VERSION_CHECK=1
  log "installing build tooling"
  "$VENV_DIR/bin/python" -m pip install --upgrade pip wheel build --retries 10

  rm -rf -- "$WHEEL_DIR"
  mkdir -p "$WHEEL_DIR"
  log "building memoryService wheel"
  "$VENV_DIR/bin/python" -m build --wheel --outdir "$WHEEL_DIR" "$SOURCE_DIR"
  local wheel
  wheel="$(find "$WHEEL_DIR" -maxdepth 1 -type f -name 'memory_service-*.whl' | sort | tail -n 1)"
  [[ -n "$wheel" && -f "$wheel" ]] || die "wheel build produced no memory_service wheel"
  log "installing wheel: $(basename "$wheel")"
  "$VENV_DIR/bin/python" -m pip install --upgrade "$wheel" --retries 10
  "$VENV_DIR/bin/python" -m pip install --force-reinstall --no-deps "$wheel"
}

install_unit() {
  cat >"$UNIT_FILE" <<EOF
[Unit]
Description=AgentArts Memory Context Service
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
User=$SERVICE_USER
Group=$SERVICE_GROUP
WorkingDirectory=$APP_ROOT
EnvironmentFile=$ENV_FILE
ExecStart=$VENV_DIR/bin/memory-service
Restart=on-failure
RestartSec=3
TimeoutStartSec=60
TimeoutStopSec=20
UMask=0027
NoNewPrivileges=true
StandardOutput=journal
StandardError=journal
SyslogIdentifier=memory-service

[Install]
WantedBy=multi-user.target
EOF
  chmod 0644 "$UNIT_FILE"
  systemctl daemon-reload
  systemctl enable "$SERVICE_NAME.service" >/dev/null
}

prepare_permissions() {
  mkdir -p "$DATA_DIR" "$LOG_DIR"
  chown -R root:"$SERVICE_GROUP" "$APP_ROOT"
  chmod 0750 "$APP_ROOT" "$DATA_DIR" "$LOG_DIR"
  chown -R "$SERVICE_USER":"$SERVICE_GROUP" "$DATA_DIR" "$LOG_DIR"
  find "$DATA_DIR" "$LOG_DIR" -type d -exec chmod 0750 {} +
  find "$DATA_DIR" "$LOG_DIR" -type f -exec chmod 0640 {} +
  chown root:"$SERVICE_GROUP" "$ENV_FILE"
  chmod 0640 "$ENV_FILE"
}

health() {
  command -v curl >/dev/null 2>&1 || die "curl is required for health checks"
  curl --fail --silent --show-error --max-time 10 "$HEALTH_URL"
  printf '\n'
}

wait_for_health() {
  local attempt consecutive=0
  for ((attempt = 1; attempt <= HEALTH_RETRIES; attempt++)); do
    if health >/dev/null 2>&1; then
      consecutive=$((consecutive + 1))
      if ((consecutive >= HEALTH_STABLE_SUCCESSES)); then
        log "service healthy after $consecutive consecutive probes: $HEALTH_URL"
        log "web logs: http://127.0.0.1:${MEMORY_SERVICE_PORT}/logs"
        log "live service logs: sudo bash $SOURCE_DIR/deploy.sh logs"
        log "live call logs: sudo bash $SOURCE_DIR/deploy.sh logs-json"
        return 0
      fi
    else
      consecutive=0
    fi
    sleep "$HEALTH_INTERVAL"
  done
  systemctl status "$SERVICE_NAME.service" --no-pager -l || true
  journalctl -u "$SERVICE_NAME.service" -n 120 --no-pager || true
  die "service did not become healthy: $HEALTH_URL"
}

install_all() {
  require_root
  resolve_python
  ensure_service_user
  stage_source
  mkdir -p "$DATA_DIR" "$LOG_DIR"
  seed_existing_data
  ensure_runtime_env
  build_and_install
  prepare_permissions
  install_unit
}

command="${1:-deploy}"
case "$command" in
  deploy)
    install_all
    systemctl restart "$SERVICE_NAME.service"
    wait_for_health
    ;;
  install)
    install_all
    log "installed; start with: systemctl start $SERVICE_NAME.service"
    ;;
  restart)
    require_root
    systemctl restart "$SERVICE_NAME.service"
    wait_for_health
    ;;
  stop)
    require_root
    systemctl stop "$SERVICE_NAME.service"
    ;;
  status)
    systemctl status "$SERVICE_NAME.service" --no-pager -l || true
    health
    ;;
  health)
    health
    ;;
  logs)
    exec journalctl -u "$SERVICE_NAME.service" -f -n 200 -o cat
    ;;
  logs-json)
    mkdir -p "$LOG_DIR"
    touch "$LOG_DIR/memory_service_calls.jsonl"
    exec tail -n 100 -F "$LOG_DIR/memory_service_calls.jsonl"
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    usage >&2
    die "unknown command: $command"
    ;;
esac
