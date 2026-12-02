#!/usr/bin/env bash
set -euo pipefail

mkdir -p /app/data /app/plugins/screeners /app/plugins/executions

if [ ! -f /app/plugins/registry.py ] && [ -d /app/.plugins_seed ]; then
  cp -a /app/.plugins_seed/. /app/plugins/
fi

if [ -d /host-ssh ]; then
  mkdir -p /root/.ssh
  chmod 700 /root/.ssh
  for f in /host-ssh/*; do
    [ -f "$f" ] || continue
    cp "$f" /root/.ssh/
  done
  chown -R root:root /root/.ssh
  chmod 600 /root/.ssh/* 2>/dev/null || true
  chmod 644 /root/.ssh/*.pub /root/.ssh/known_hosts* 2>/dev/null || true
fi

if [ "$#" -gt 0 ]; then
  exec "$@"
fi

backend_pid=""
frontend_pid=""
shutting_down=0

shutdown() {
  local sig="${1:-TERM}"
  if [ "$shutting_down" -eq 1 ]; then
    return
  fi
  shutting_down=1
  if [ -n "${frontend_pid:-}" ] && kill -0 "$frontend_pid" 2>/dev/null; then
    kill -s "$sig" "$frontend_pid" 2>/dev/null || true
  fi
  if [ -n "${backend_pid:-}" ] && kill -0 "$backend_pid" 2>/dev/null; then
    kill -s "$sig" "$backend_pid" 2>/dev/null || true
  fi
  wait "${frontend_pid:-}" 2>/dev/null || true
  wait "${backend_pid:-}" 2>/dev/null || true
}

trap 'shutdown TERM; exit 0' SIGTERM
trap 'shutdown INT; exit 0' SIGINT

uvicorn web.server:app --host 0.0.0.0 --port 8080 &
backend_pid=$!

HOSTNAME=0.0.0.0 PORT=3000 node /app/frontend/server.js &
frontend_pid=$!

set +e
wait -n "$backend_pid" "$frontend_pid"
exit_code=$?
set -e

shutdown TERM
if [ "$exit_code" -eq 0 ]; then
  exit 1
fi
exit "$exit_code"
