#!/usr/bin/env bash
if grep -q $'\r' "$0" 2>/dev/null; then
  sed -i 's/\r$//' "$0"
  exec bash "$0" "$@"
fi
set -euo pipefail

AI_ROOT="${AI_ROOT:-/opt/ai}"
APP_ROOT="${MEMORY_SERVICE_INSTALL:-$AI_ROOT/memory-service}"
SERVICE_NAME="${MEMORY_SERVICE_SERVICE_NAME:-memory-service}"
UNIT_FILE="/etc/systemd/system/${SERVICE_NAME}.service"

[[ "$(id -u)" -eq 0 ]] || { echo "run as root" >&2; exit 1; }

systemctl stop "$SERVICE_NAME.service" 2>/dev/null || true
systemctl disable "$SERVICE_NAME.service" 2>/dev/null || true
rm -f "$UNIT_FILE"
systemctl daemon-reload
systemctl reset-failed "$SERVICE_NAME.service" 2>/dev/null || true

case "$APP_ROOT" in
  "$AI_ROOT"/memory-service|/opt/ai/memory-service) ;;
  *)
    echo "refusing to clean unexpected APP_ROOT: $APP_ROOT" >&2
    exit 1
    ;;
esac

if [[ "${PURGE_MEMORY_SERVICE_DATA:-0}" == "1" ]]; then
  rm -rf -- "$APP_ROOT"
  echo "memoryService removed with data: $APP_ROOT"
else
  rm -rf -- "$APP_ROOT/app" "$APP_ROOT/venv" "$APP_ROOT/wheels"
  echo "memoryService application removed; preserved data, logs, and environment under: $APP_ROOT"
  echo "set PURGE_MEMORY_SERVICE_DATA=1 to remove persistent memory data explicitly"
fi
