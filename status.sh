#!/usr/bin/env bash
# status.sh — container state, API health, served model id, and current RAM/VRAM use.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/config.sh"

echo "container:"
docker ps -a --filter "name=^${CONTAINER_NAME}$" --format "  {{.Names}} · {{.Status}} · restart={{.Label \"x\"}}" 2>/dev/null || true
docker inspect -f "  restart-policy={{.HostConfig.RestartPolicy.Name}} running={{.State.Running}}" "$CONTAINER_NAME" 2>/dev/null || echo "  (not created)"

code="$(curl -s -o /dev/null -m 5 -w '%{http_code}' "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null || true)"
case "$code" in
  200) echo "api: OK (HTTP 200) on :${PORT}";
       curl -s -m 5 "http://127.0.0.1:${PORT}/v1/models" | python3 -c 'import sys,json;print("  served:",json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true ;;
  ""|000) echo "api: not answering yet on :${PORT} (still loading? ./status.sh again, or: docker logs --tail 50 ${CONTAINER_NAME})" ;;
  *) echo "api: HTTP ${code} on :${PORT}" ;;
esac

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "gpu:  $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null)"
fi
echo "ram:  $(free -g | awk '/Mem:/{print "used "$3"G / "$2"G  avail "$7"G"}')"
