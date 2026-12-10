#!/usr/bin/env bash
# stop.sh — stop and remove the Qwen3.8-Flash-Next engine container.
# The weights and the compiled-kernel cache ($TF_CACHE) are left in place, so a restart is fast.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/config.sh"

docker stop "$CONTAINER_NAME" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
echo "stopped and removed: $CONTAINER_NAME"
