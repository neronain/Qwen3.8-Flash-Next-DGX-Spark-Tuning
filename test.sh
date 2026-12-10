#!/usr/bin/env bash
# test.sh — prove the server works and that the prompt cache is active.
#   1. /v1/models           reachable + served id
#   2. chat                 a short English answer
#   3. Thai                 a fluent Thai answer (thinking off)
#   4. prompt cache         a large prompt twice: cold prefill vs warm (cache hit)
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/config.sh"

BASE="http://127.0.0.1:${PORT}/v1"

python3 - "$BASE" <<'PY'
import json, sys, time, urllib.request
BASE = sys.argv[1]

def post(path, payload, timeout=180):
    req = urllib.request.Request(BASE + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    t = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=timeout))
    return d, time.time() - t

mid = json.load(urllib.request.urlopen(BASE + "/models", timeout=10))["data"][0]["id"]
print("1. models    OK  served id =", mid[:70])

d, _ = post("/chat/completions", {"model": mid, "messages": [{"role": "user", "content": "Reply with the single word READY."}],
                                  "max_tokens": 16, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
print("2. chat      ->", repr(d["choices"][0]["message"]["content"].strip()[:40]))

d, _ = post("/chat/completions", {"model": mid, "messages": [{"role": "user", "content": "อธิบายสั้น ๆ เป็นภาษาไทยว่า vector database คืออะไร ใน 1 ประโยค"}],
                                  "max_tokens": 120, "temperature": 0.6, "chat_template_kwargs": {"enable_thinking": False}})
print("3. thai      ->", d["choices"][0]["message"]["content"].strip()[:120])

# A large shared prefix so prefill dominates: cold is slow, warm is near-instant if the cache works.
prefix = "เอกสารอ้างอิง: " + ("ระบบ RAG ของเราใช้ vector store เก็บเวกเตอร์ของเอกสารจำนวนมากเพื่อค้นหาความคล้าย. " * 1000)
def one():
    d, dt = post("/chat/completions", {"model": mid, "messages": [{"role": "user", "content": prefix + "\n\nReply OK"}],
                                       "max_tokens": 1, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    u = d["usage"]; pcd = u.get("prompt_tokens_details") or {}
    return dt, u.get("prompt_tokens"), pcd.get("cached_tokens")
print("4. prompt cache (same large prompt x3):")
for label in ("   cold ", "   warm1", "   warm2"):
    dt, p, c = one()
    print(f"{label}  time={dt:6.2f}s  prompt={p}  cached={c}")
print("   -> a big drop from cold to warm means the prompt cache is working.")
PY
