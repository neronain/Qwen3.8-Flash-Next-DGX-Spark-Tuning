#!/usr/bin/env bash
# start.sh — serve Qwen3.8-Flash-Next on one DGX Spark (GB10) with the TensorFold engine.
#
# Reads config.sh (and ./.env if present), resolves the model folder, then runs the engine
# container with the tuned flags baked in. The container uses --restart unless-stopped, so it
# comes back by itself after a reboot or a crash, keeping these exact args (a bare `docker restart`
# is safe; it does not forget the prompt cache).
#
#   ./start.sh                 # start with the defaults in config.sh
#   PORT=8030 ./start.sh       # override any config value from the environment
set -Eeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/config.sh"

die() { echo "ERROR: $*" >&2; exit 1; }

# ---- checks ------------------------------------------------------------------
command -v docker >/dev/null || die "docker not found — install Docker + NVIDIA Container Toolkit"
docker info >/dev/null 2>&1 || die "cannot use docker — add your user to the docker group: sudo usermod -aG docker \$USER, then re-login"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image '$IMAGE' not found — see README 'The engine image' (build it from the MiaAI-Lab recipe or load the tarball), or set IMAGE=..."

# ---- resolve the model folder ------------------------------------------------
if [ -z "${MODEL_DIR:-}" ]; then
  repo_dir="$HF_CACHE/hub/models--${MODEL_REPO//\//--}"
  [ -d "$repo_dir/snapshots" ] || die "model not found in cache: $repo_dir
  download it first:  hf download $MODEL_REPO
  (or set MODEL_DIR=/path/to/model)"
  MODEL_DIR="$(find "$repo_dir/snapshots" -mindepth 1 -maxdepth 1 -type d | sort | tail -1)"
fi
[ -f "$MODEL_DIR/config.json" ] || die "no config.json in MODEL_DIR=$MODEL_DIR — is the download complete?"
mkdir -p "$TF_CACHE"

# ---- refuse to start on top of a running container ---------------------------
if [ -n "$(docker ps -q --filter "name=^${CONTAINER_NAME}$")" ]; then
  die "'${CONTAINER_NAME}' is already running — './stop.sh' first (or './status.sh' to inspect)"
fi
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true   # clear any stopped leftover

# ---- assemble serve args -----------------------------------------------------
serve_args=(
  tensorfold-native serve "/root/.cache/huggingface/hub/models--${MODEL_REPO//\//--}/snapshots/$(basename "$MODEL_DIR")"
  --name "$SERVED_NAME" --host "$HOST" --port "$PORT"
  --context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS"
  --temperature "$TEMPERATURE" --top-p "$TOP_P" --top-k "$TOP_K"
  --kv-dtype "$KV_DTYPE" --prompt-cache-gib "$PROMPT_CACHE_GIB"
)
[ "$THINKING" = 1 ] && serve_args+=(--thinking) || serve_args+=(--no-thinking)
if [ "$VISION" = 1 ]; then
  serve_args+=(--vision --vision-max-images "$VISION_MAX_IMAGES" --vision-max-videos "$VISION_MAX_VIDEOS" --vision-image-tokens "$VISION_IMAGE_TOKENS")
fi

echo "starting ${CONTAINER_NAME}"
echo "  model:   $MODEL_DIR"
echo "  serving: $SERVED_NAME on ${HOST}:${PORT}  (context $CONTEXT · parallel $PARALLEL · prompt-cache ${PROMPT_CACHE_GIB} GiB)"

docker run -d --name "$CONTAINER_NAME" --restart unless-stopped --no-healthcheck \
  --gpus all --network host --ipc host \
  --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  --security-opt label=disable \
  --volume "$HF_CACHE:/root/.cache/huggingface:ro" \
  --volume "$TF_CACHE:/cache" \
  --env TF_FLASHNEXT_DEPTH="$TF_FLASHNEXT_DEPTH" \
  --env TF_FLASHNEXT_YARN="$TF_FLASHNEXT_YARN" \
  --env TF_FLASHNEXT_PRODUCT_STREAMS="$TF_FLASHNEXT_PRODUCT_STREAMS" \
  --env TF_FLASHNEXT_PREFILL_TAIL="$TF_FLASHNEXT_PREFILL_TAIL" \
  --env TENSORFOLD_IMAGE_TOKENS="$TENSORFOLD_IMAGE_TOKENS" \
  --env TENSORFOLD_VIDEO_TOKENS="$TENSORFOLD_VIDEO_TOKENS" \
  --env TENSORFOLD_VISION_WORKSPACE_MIB="$TENSORFOLD_VISION_WORKSPACE_MIB" \
  --env TENSORFOLD_MAX_IMAGES="$TENSORFOLD_MAX_IMAGES" \
  --env TENSORFOLD_MEMORY_RESERVE_GIB="$MEMORY_RESERVE_GIB" \
  --env TENSORFOLD_NO_UPDATE_CHECK="$TENSORFOLD_NO_UPDATE_CHECK" \
  --env HF_HUB_OFFLINE="$HF_HUB_OFFLINE" \
  --entrypoint /opt/nvidia/nvidia_entrypoint.sh \
  "$IMAGE" "${serve_args[@]}"

echo "started. follow the load with:  ./status.sh   ·   docker logs -f ${CONTAINER_NAME}"
echo "the model is ready when ./status.sh shows the API answering (first load ~1-2 min)."
