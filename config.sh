# config.sh — tuned defaults for serving Qwen3.8-Flash-Next on one DGX Spark (GB10) with TensorFold.
# Sourced by start.sh / stop.sh / status.sh / test.sh. Override any value from the environment
# or by copying .env.example to .env (./.env is sourced last and wins).
#
# These defaults are the settings validated on a GB10 (128 GB). Change them for your box with care —
# see "Tuning notes" in README.md before raising CONTEXT, PARALLEL or PROMPT_CACHE_GIB.

# ---- container / image -------------------------------------------------------
: "${CONTAINER_NAME:=qwen38-flash-next-tf}"
# TensorFold engine image for Qwen3.8-Flash-Next. Prebuilt; see README "The engine image".
: "${IMAGE:=tensorfold-qwen38:zig-db28187}"

# ---- model -------------------------------------------------------------------
# Either point MODEL_DIR straight at a model folder, or leave it empty and let the kit
# resolve the latest snapshot of MODEL_REPO inside HF_CACHE.
: "${MODEL_REPO:=azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound}"
: "${MODEL_DIR:=}"
: "${SERVED_NAME:=Qwen3.8-Flash-Next}"          # model id clients send (/v1 "model")

# ---- host paths (bind-mounted into the container) ----------------------------
: "${HF_CACHE:=$HOME/.cache/huggingface}"        # mounted read-only at /root/.cache/huggingface
: "${TF_CACHE:=$HOME/.cache/tensorfold-qwen38}"  # mounted read-write at /cache (compiled kernels)

# ---- serving -----------------------------------------------------------------
: "${HOST:=0.0.0.0}"                             # 127.0.0.1 to keep it local-only
: "${PORT:=8888}"                                # OpenAI-compatible API on /v1
: "${CONTEXT:=262144}"                           # KV window; context_per_request = CONTEXT / PARALLEL
: "${PARALLEL:=8}"                               # concurrent request slots
: "${MAX_TOKENS:=32768}"                         # cap when the client sends no max_tokens
: "${KV_DTYPE:=fp8}"                             # KV cache dtype (fp8 halves KV memory)
: "${PROMPT_CACHE_GIB:=16}"                      # prefill reuse across turns — the main tuning gain
: "${MEMORY_RESERVE_GIB:=10}"                    # headroom left for the OS on the unified pool

# ---- sampling defaults (server-side; clients may override per request) -------
: "${TEMPERATURE:=1.0}"
: "${TOP_P:=0.95}"
: "${TOP_K:=20}"
: "${THINKING:=1}"                               # 1 = enable reasoning (--thinking); 0 = --no-thinking

# ---- vision (this build is multimodal) ---------------------------------------
: "${VISION:=1}"                                 # 1 = accept images/video; 0 = text only
: "${VISION_MAX_IMAGES:=50}"
: "${VISION_MAX_VIDEOS:=4}"
: "${VISION_IMAGE_TOKENS:=16384}"

# ---- TensorFold engine env (FlashNext kernels; defaults validated on GB10) ----
: "${TF_FLASHNEXT_DEPTH:=15}"
: "${TF_FLASHNEXT_YARN:=0}"
: "${TF_FLASHNEXT_PRODUCT_STREAMS:=2}"
: "${TF_FLASHNEXT_PREFILL_TAIL:=512}"
: "${TENSORFOLD_IMAGE_TOKENS:=16384}"
: "${TENSORFOLD_VIDEO_TOKENS:=16384}"
: "${TENSORFOLD_VISION_WORKSPACE_MIB:=2048}"
: "${TENSORFOLD_MAX_IMAGES:=50}"
: "${TENSORFOLD_NO_UPDATE_CHECK:=1}"
: "${HF_HUB_OFFLINE:=1}"                          # weights are already local; don't phone home

# Load local overrides last (git-ignored).
if [ -f "$(dirname "${BASH_SOURCE[0]}")/.env" ]; then
  # shellcheck disable=SC1091
  . "$(dirname "${BASH_SOURCE[0]}")/.env"
fi
