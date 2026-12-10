# Qwen3.8-Flash-Next on DGX Spark — serve and tune with TensorFold

Scripts that serve **Qwen3.8-Flash-Next** (the `azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound` INT4 build — a 125B MoE, 512 experts / 5 active, image+text, with reasoning) on a single **NVIDIA DGX Spark (GB10, 128 GB unified memory)** using the [TensorFold](https://github.com/MiaAI-Lab) engine, tuned for a large KV window **and a prompt cache** so agent turns prefill once instead of every turn.

This repo does **not** contain the engine or the weights. It is the thin, reproducible layer on top: one `docker run` with the validated flags, plus small scripts to start, stop, check and test. The engine image is built from Mia AI's recipe and the weights come from Hugging Face — see [Requirements](#requirements).

> Sibling kit, same house style, different shape: [Qwen4-35B-FP8-DGX-Spark-Tuning](https://github.com/neronain/Qwen4-35B-FP8-DGX-Spark-Tuning) wraps Mia's **recipe** (`install.sh` + `tune-1m.sh`). Qwen3.8 here runs from a **prebuilt image with a single `docker run`**, so this kit is self-contained `start.sh` / `stop.sh` / `status.sh` / `test.sh` + `config.sh` instead.

| File | Purpose |
|---|---|
| `config.sh` | all tunable defaults in one place (sourced by every script) |
| `.env.example` | copy to `.env` to override per machine (git-ignored) |
| `start.sh` | run the engine container with the tuned flags; `--restart unless-stopped` |
| `stop.sh` | stop and remove the container (weights + kernel cache kept) |
| `status.sh` | container state, API health, served id, RAM/VRAM |
| `test.sh` | models + chat + Thai + a cold-vs-warm **prompt-cache** benchmark |

## Requirements

- **NVIDIA DGX Spark (GB10)**, DGX OS, ~128 GB unified memory.
- **Docker + NVIDIA Container Toolkit** — `docker run --gpus all` works and your user is in the `docker` group.
- **python3** and **curl** (for `status.sh` / `test.sh`).
- **The engine image** `tensorfold-qwen38:zig-db28187` present locally — see below.
- **The weights** downloaded into `~/.cache/huggingface`:
  ```bash
  hf download azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound
  ```
  (~60–70 GB; `pip install -U huggingface_hub` if you have no `hf`.)

### The engine image

`tensorfold-qwen38:zig-db28187` is a TensorFold image (NVIDIA PyTorch base + compiled FlashNext kernels for `sm_121`, tag = TensorFold version + patches hash). It is built by Mia AI's recipe [`MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold`](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold): its `./start.sh` runs `scripts/prepare.sh`, which builds the image (and can `docker pull` a matching prebuilt from GHCR). Obtain it by cloning that recipe and running its `./start.sh` once, then set `IMAGE=` here if your tag differs:

```bash
git clone https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold.git
cd Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold
git checkout 4238157bcddc62d38cdab876be2eea94c8cca8aa   # pinned: the recipe these flags were validated against
./scripts/prepare.sh                                    # builds/pulls the engine image
```

Check it is there: `docker image inspect tensorfold-qwen38:zig-db28187 >/dev/null && echo ok`.

> **Pinned recipe commit:** [`4238157`](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/commit/4238157bcddc62d38cdab876be2eea94c8cca8aa) — `main` as of 2026-11-30 (past the `v0.6.0` tag), the state these flags were validated against. The image tag's `db28187` is the TensorFold engine source ref baked into the build, not the recipe commit — pin the recipe commit above for a reproducible image, and keep `IMAGE=` pointed at whatever tag `prepare.sh` produces.

> The recipe's own `./start.sh` serves its default checkpoint, NVIDIA's FP4 export `nvidia/Qwen3.8-Flash-Next-FP4-Local`. This kit is the thin layer that instead serves the **`azampatti` INT4 build** with the prompt-cache tuning baked in — same engine image, different checkpoint + flags.

## Quick start

```bash
git clone https://github.com/neronain/Qwen3.8-Flash-Next-DGX-Spark-Tuning.git
cd Qwen3.8-Flash-Next-DGX-Spark-Tuning
./start.sh
```

Override anything from the environment or a `.env` file:

```bash
PORT=8030 PROMPT_CACHE_GIB=24 ./start.sh
```

Then:

```bash
./status.sh     # wait until the API answers (first load ~1-2 min)
./test.sh       # chat + Thai + prompt-cache benchmark
```

The server speaks the OpenAI API at `http://<host>:8888/v1`, model id `Qwen3.8-Flash-Next`.

## Configuration

Set these in the environment or in `.env` (see `.env.example`). Defaults are validated on a GB10.

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8888` | OpenAI-compatible API port (`/v1`) |
| `HOST` | `0.0.0.0` | bind address; `127.0.0.1` keeps it local-only |
| `SERVED_NAME` | `Qwen3.8-Flash-Next` | model id clients send |
| `MODEL_REPO` | `azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound` | resolved from the HF cache |
| `MODEL_DIR` | — | serve this folder directly instead of resolving `MODEL_REPO` |
| `CONTEXT` | `262144` | KV window; context per request = `CONTEXT / PARALLEL` |
| `PARALLEL` | `8` | concurrent request slots |
| `MAX_TOKENS` | `32768` | cap used when a client sends no `max_tokens` |
| `KV_DTYPE` | `fp8` | KV cache dtype (fp8 halves KV memory) |
| `PROMPT_CACHE_GIB` | `16` | **prefill reuse across turns — the main tuning gain** |
| `MEMORY_RESERVE_GIB` | `10` | headroom left for the OS on the unified pool |
| `THINKING` | `1` | `0` serves with `--no-thinking` |
| `VISION` | `1` | `0` serves text-only |
| `IMAGE` | `tensorfold-qwen38:zig-db28187` | engine image tag |
| `HF_CACHE` / `TF_CACHE` | `~/.cache/huggingface` / `~/.cache/tensorfold-qwen38` | host mounts |

## What this kit tunes (and why)

| Flag / env | Stock serve | This kit | Why |
|---|---|---|---|
| `--prompt-cache-gib` | not set | **16** | without it the engine prefills the whole prompt every turn; with it, repeated context (agent system prompt, long document) is reused and warm turns are ~2 orders of magnitude faster |
| `--kv-dtype` | — | **fp8** | halves KV-cache memory so a larger `CONTEXT` fits in the shared 128 GB pool |
| `CONTEXT` / `PARALLEL` | — | **262144 / 8** | ~32K tokens per request across 8 slots — sized for agent/chat concurrency without starving RAM |
| `MEMORY_RESERVE_GIB` | 0 | **10** | leaves the OS headroom on the unified pool so a prefill spike doesn't OOM |
| `--thinking` | — | **on** | Qwen3.8-Flash-Next is a reasoning model; keep budgets generous (`MAX_TOKENS`) so thinking doesn't eat the whole answer |

Change them with environment variables, e.g. `PARALLEL=4 PROMPT_CACHE_GIB=24 ./start.sh`.

## Verifying the prompt cache

`./test.sh` sends one large prompt three times. The cache works when the warm calls collapse to a fraction of the cold prefill:

```
4. prompt cache (same large prompt x3):
   cold   time= 12.72s  prompt=33023  cached=0
   warm1  time=  0.17s  prompt=33023  cached=33016
   warm2  time=  0.15s  prompt=33023  cached=33016
```

Measured on a GB10 with the defaults above: cold prefill of a 33K-token prompt **12.7 s → 0.15 s warm** (~85×), 33,016 of 33,023 tokens served from cache. RAM after start ~78 / 121 GiB. Small prompts (under a few thousand tokens) prefill cheaply either way, so the gain only shows on large or repeated context — exactly the agent case.

## Restarting

`start.sh` bakes every flag into the `docker run` and sets `--restart unless-stopped`, so the container **keeps its args** across `docker restart` and across a reboot — the prompt cache is not lost. To change settings, edit `.env` (or pass env vars), then `./stop.sh && ./start.sh`.

## Client settings

- Base URL `http://<host>:8888/v1`, model `Qwen3.8-Flash-Next`, any API key (the server does not check it).
- Reasoning is on; send `chat_template_kwargs: {"enable_thinking": false}` for a direct answer, or raise `max_tokens` so the thinking budget doesn't consume the reply.
- Set the client's context window to match `CONTEXT` (262144 by default).

## Known limitations

- **No API key.** The server does not authenticate. With `HOST=0.0.0.0` the port is open on every interface — expose it only on a trusted network (e.g. Tailscale) or put an authenticating reverse proxy in front. `HOST=127.0.0.1` keeps it local.
- **Unified memory is shared.** `CONTEXT`, `PARALLEL` and `PROMPT_CACHE_GIB` all draw on the same 128 GB pool as the OS. Raise them one at a time and watch `./status.sh`; back off if RAM nears the limit.
- Tuning values are validated for this INT4 build on a GB10. A different quant, model folder or box may need different sizing.

## Credits

- Engine: TensorFold by Mia AI — the FlashNext kernels and `tensorfold-native serve`; built by the recipe [`MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold`](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold).
- Weights: `azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound` (Qwen3.8-Flash-Next, AutoRound INT4).
- This kit packages and documents the serving configuration; it includes neither the engine nor the weights.

## License

MIT for the scripts in this repository (see `LICENSE`). The engine image and the model weights carry their own licenses from their respective projects.
