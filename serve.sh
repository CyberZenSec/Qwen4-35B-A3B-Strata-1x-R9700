#!/usr/bin/env bash
# Launch Qwen4-35B-A3B on 1x AMD Radeon AI PRO R9700 32 GB (gfx1201) at 100% GPU experts (10,240/10,240).
#
# Verified presets (select via PROFILE=...; add R9700_FAST=1 for v0.2.34 fast mode):
#   8x128k-shared  (v0.2.34) 8x128K (1.05M) shared paged all-VRAM int8 KV + CoW -> 218/309 c=1, 406.8 c=8, 8.3K prefill, 5.0 GiB free, 40/41 gate
#   8x32k-vram     (v0.2.34) 8x32K  (262K)  private all-VRAM int8 KV, text-only -> 197/272 c=1, 413.8 c=8 (or 237/289/355 @ c=2/4/8, 8.8K pf w/ BATCH_DF2=1)
#   6x128k-vram              6x128K (786K)  all-VRAM int8 KV, text-only         -> 100% GPU experts (on v0.2.34, prefer 8x128k-shared)
#   6x256k-vision            6x256K (1.57M) int8 KV (48K hot) + GPU vis         -> 100% GPU experts, 16 img in 4.21s
#   4x256k-vision            4x256K (1.05M) int8 KV (96K hot) + GPU vis         -> 100% GPU experts, fast deep 256K
#   8x256k-vision            8x256K (2.10M) k8v4 KV (48K hot) + GPU vis         -> 100% GPU experts, 2.1M total slot ctx
#   8x128k-hot80k            8x128K (1.05M) int8 KV (80K hot), text-only        -> 100% GPU experts, max 128K concurrency
set -euo pipefail

STRATA_HOME="${STRATA_HOME:-$HOME/strata-qwen4-r9700}"
MODELS_DIR="${MODELS_DIR:-$STRATA_HOME/models}"
BIN_DIR="${BIN_DIR:-$STRATA_HOME/bin-gfx1201-w64}"
CTRL_DIR="${CTRL_DIR:-$STRATA_HOME/control}"
if [ ! -d "$CTRL_DIR" ] && [ -d "$STRATA_HOME/src/Strata/terminal" ]; then
  CTRL_DIR="$STRATA_HOME/src/Strata/terminal"
fi
if [ -z "${PYBIN:-}" ]; then
  if [ -x "$CTRL_DIR/python/bin/python3" ]; then
    PYBIN="$CTRL_DIR/python/bin/python3"
  else
    PYBIN="python3"
  fi
fi

PROFILE="${PROFILE:-8x128k-shared}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18041}"
PLE_IO="${PLE_IO:-direct}"            # direct/mmap = works on 32 GB RAM hosts; ram = optional on >=64 GB RAM
EFFORT="${EFFORT:-off}"               # off | low | medium | high
R9700_FAST="${R9700_FAST:-1}"         # 1 = STRATA_R9700_Q4=1 fast mode (v0.2.34: 218/309 solo, 407-414 c=8); 0 = bit-exact default
R9700_SAFE_PREFILL="${R9700_SAFE_PREFILL:-1}" # 1 = apply upstream #10026/#10027 workarounds (still required in v0.2.34: 8/16 unmitigated vs 40/41 mitigated)
BATCH_DF2="${BATCH_DF2:-0}"           # 0 = peak c=1 & c=8 (407-414 tok/s); 1 = fixed-width MAXX=3 (237 c=2, 289 c=4, 355 c=8, 8.8K prefill)
BATCH_WIDE_DF2="${BATCH_WIDE_DF2:-1}"
BATCH_DF2_CONF="${BATCH_DF2_CONF:-0}" # 0 = fixed draft width (0 graph evictions)
BATCH_DF2_MAXX="${BATCH_DF2_MAXX:-3}" # 3 drafts/slot/window
BATCH_SUFFIX="${BATCH_SUFFIX:-0}"
DF2_MAX_ACTIVE="${DF2_MAX_ACTIVE:-6}" # Optional backoff above 6 active slots
EXTRA_BATCH="${EXTRA_BATCH:-1}"       # 1 = PR #9165 + parallel batch overlap switches
WIN_PREFILL="${WIN_PREFILL:-0}"       # 1 = legacy pre-v0.2.32 16K prefill switch stack

# Apply preset defaults (any individual variable can still be overridden via env)
case "$PROFILE" in
  8x128k-shared)
    : "${BATCH:=8}" "${MAX_CTX:=131072}" "${KV_FMT:=int8}" "${KV_RESIDENT:=0}"
    : "${SHARED_KV_POOL:=1}" "${PREFIX_COW:=1}" "${NO_PREFILL_BORROW:=1}"
    : "${VRAM_RESERVE_MIB:=512}" "${PREFILL:=4096}" "${VISION:=0}"
    ;;
  8x32k-vram)
    : "${BATCH:=8}" "${MAX_CTX:=32768}" "${KV_FMT:=int8}" "${KV_RESIDENT:=0}"
    : "${SHARED_KV_POOL:=0}" "${PREFIX_COW:=0}" "${NO_PREFILL_BORROW:=1}"
    : "${VRAM_RESERVE_MIB:=512}" "${PREFILL:=4096}" "${VISION:=0}"
    ;;
  6x128k-vram)
    : "${BATCH:=6}" "${MAX_CTX:=131072}" "${KV_FMT:=int8}" "${KV_RESIDENT:=0}"
    : "${SHARED_KV_POOL:=0}" "${PREFIX_COW:=0}" "${NO_PREFILL_BORROW:=0}"
    : "${VRAM_RESERVE_MIB:=512}" "${PREFILL:=auto:16384}" "${VISION:=0}"
    ;;
  6x256k-vision)
    : "${BATCH:=6}" "${MAX_CTX:=262144}" "${KV_FMT:=int8}" "${KV_RESIDENT:=49152}"
    : "${SHARED_KV_POOL:=0}" "${PREFIX_COW:=0}" "${NO_PREFILL_BORROW:=0}"
    : "${VRAM_RESERVE_MIB:=2200}" "${PREFILL:=auto:16384}" "${VISION:=1}"
    ;;
  4x256k-vision)
    : "${BATCH:=4}" "${MAX_CTX:=262144}" "${KV_FMT:=int8}" "${KV_RESIDENT:=98304}"
    : "${SHARED_KV_POOL:=0}" "${PREFIX_COW:=0}" "${NO_PREFILL_BORROW:=0}"
    : "${VRAM_RESERVE_MIB:=2200}" "${PREFILL:=auto:16384}" "${VISION:=1}"
    ;;
  8x256k-vision)
    : "${BATCH:=8}" "${MAX_CTX:=262144}" "${KV_FMT:=k8v4}" "${KV_RESIDENT:=49152}"
    : "${SHARED_KV_POOL:=0}" "${PREFIX_COW:=0}" "${NO_PREFILL_BORROW:=0}"
    : "${VRAM_RESERVE_MIB:=2200}" "${PREFILL:=auto:16384}" "${VISION:=1}"
    ;;
  8x128k-hot80k)
    : "${BATCH:=8}" "${MAX_CTX:=131072}" "${KV_FMT:=int8}" "${KV_RESIDENT:=81920}"
    : "${SHARED_KV_POOL:=0}" "${PREFIX_COW:=0}" "${NO_PREFILL_BORROW:=0}"
    : "${VRAM_RESERVE_MIB:=512}" "${PREFILL:=auto:16384}" "${VISION:=0}"
    ;;
  *)
    echo "Unknown PROFILE '$PROFILE'. Choose: 8x128k-shared | 8x32k-vram | 6x128k-vram | 6x256k-vision | 4x256k-vision | 8x256k-vision | 8x128k-hot80k" >&2
    exit 1
    ;;
esac

CONV_CACHE_MIB="${CONV_CACHE_MIB:-2048}"
# Leave DRAFT_CAP / DRAFT_CONF unset on v0.2.32 so R9700 Hybrid Tree32 (cap=8, conf=0.30) stays active!
# On pre-v0.2.32 builds, set DRAFT_CAP=4 DRAFT_CONF=0.10.
DRAFT_CAP="${DRAFT_CAP:-}"
DRAFT_CONF="${DRAFT_CONF:-}"

TRUNK_GGUF="${TRUNK_GGUF:-$MODELS_DIR/trunk40-UD-IQ4_XS.gguf}"
PACK_DIR="${PACK_DIR:-$MODELS_DIR/pack}"
PLE_GGUF="${PLE_GGUF:-$MODELS_DIR/Qwen4-35B-A3B-engram-Q8_0.gguf_file}"
EXPERT_PROFILE="${EXPERT_PROFILE:-$MODELS_DIR/expert-profile-40x256-real.bin}"
DFLASH2_PACK="${DFLASH2_PACK:-$MODELS_DIR/dflash2-q4sel.pack}"
DRAFT_VOCAB="${DRAFT_VOCAB:-$MODELS_DIR/draft_vocab_en.bin}"
MMPROJ_GGUF="${MMPROJ_GGUF:-$MODELS_DIR/mmproj-BF16.gguf}"
VISION_BIN="${VISION_BIN:-$BIN_DIR/strata-vision-hip}"
TOKENIZER_DIR="${TOKENIZER_DIR:-$PACK_DIR/tokenizer}"
CONFIG_PATH="${CONFIG_PATH:-$STRATA_HOME/active-config.json}"
LOG_PATH="${LOG_PATH:-$STRATA_HOME/engine.log}"

"$PYBIN" - "$CONFIG_PATH" << PY
import json, sys

cfg_path = sys.argv[1]
batch = int("$BATCH")
kv_res = int("$KV_RESIDENT")
vision = "$VISION" == "1"
extra_batch = "$EXTRA_BATCH" == "1"
win_prefill = "$WIN_PREFILL" == "1"

args = [
    "--pack", "$PACK_DIR",
    "--native", "$TRUNK_GGUF",
    "--native-dense-gguf", "$TRUNK_GGUF",
    "--ple-gguf", "$PLE_GGUF",
    "--ple-io", "$PLE_IO",
    "--expert-profile", "$EXPERT_PROFILE",
    "--expert-cache", "auto",
    "--mmap-experts",
    "--prefill", "$PREFILL",
    "--vram-reserve-mib", "$VRAM_RESERVE_MIB",
    "--max-context", "$MAX_CTX",
    "--kv", "$KV_FMT",
    "--prompt-cache", str(batch),
    "--prompt-cache-every", "2048",
    "--prompt-cache-tail",
    "--conversation-cache-mib", "$CONV_CACHE_MIB",
    "--draft", "dflash2",
    "--draft-model", "$DFLASH2_PACK",
    "--draft-fallback", "none",
    "--draft-tap", "block-input",
    "--spec", "8",
    "--suffix-draft", "3",
    "--lookup-max-t", "64",
    "--mtp-draft-vocab", "$DRAFT_VOCAB",
]
if "$NO_PREFILL_BORROW" == "1":
    args += ["--no-prefill-borrow"]
if "$DRAFT_CAP":
    args += ["--draft-cap", "$DRAFT_CAP"]
if "$DRAFT_CONF":
    args += ["--draft-conf", "$DRAFT_CONF"]
if kv_res > 0:
    args += ["--kv-resident", str(kv_res)]
if batch > 1:
    args += ["--batch", str(batch)]
if vision:
    args += ["--vision"]

# Explicit PR #9165 bit-exact gfx12 switches
# Note: Do NOT combine STRATA_KQP_R9700=1 with STRATA_R9700_Q4=1 on v0.2.34 (Niko1221/Strata#10247 GPU deadlock).
env = {
    "STRATA_ROUTE_WIN": "1",
    "STRATA_Q8_PACKED": "1",
}
if "$SHARED_KV_POOL" == "1":
    env["STRATA_SHARED_KV_POOL"] = "1"
    if "$PREFIX_COW" == "1":
        env["STRATA_PREFIX_COW"] = "1"
if "$R9700_FAST" == "1":
    env["STRATA_R9700_Q4"] = "1"
    if "$R9700_SAFE_PREFILL" == "1":
        # Mitigate upstream Niko1221/Strata#10026 (still reproduces 8/16 unmitigated in v0.2.34)
        # and #10027 (GCVM_L2_PROTECTION_FAULT at token 28,672 under --kv-resident).
        env.update({
            "STRATA_R9700_Q4_PF_W16_BF16": "0",
            "STRATA_R9700_Q4_PF_PA_Q8": "0",
            "STRATA_SELECT_WMMA": "0",
        })
if batch > 1:
    env.update({
        "STRATA_CKPT_POOL": "1",
        "STRATA_CKPT_POOL_READY": "4",
        "STRATA_SLOT_CKPT_MOVE": "1",
        "STRATA_SLOT_COPY_DIRECT": "1",
        "STRATA_SLOT_COPY_BATCHSYNC": "1",
        "STRATA_BATCH_GDN_GROUPS": "1",
        "STRATA_BATCH_ATTN_ROWS": "1",
        "STRATA_BATCH_SELF_COMMIT": "1",
        "STRATA_QSA_SLOTS": "1",
        "STRATA_BATCH_DF2": "$BATCH_DF2",
    })
    if "$BATCH_DF2" != "0":
        env.update({
            "STRATA_BATCH_WIDE_DF2": "$BATCH_WIDE_DF2",
            "STRATA_BATCH_DF2_CONF": "$BATCH_DF2_CONF",
            "STRATA_BATCH_DF2_MAXX": "$BATCH_DF2_MAXX",
            "STRATA_BATCH_SUFFIX": "$BATCH_SUFFIX",
        })
        if int("$DF2_MAX_ACTIVE") > 0:
            env["STRATA_DF2_MAX_ACTIVE_SLOTS"] = "$DF2_MAX_ACTIVE"
    if extra_batch:
        env.update({
            "STRATA_BATCH_ASYNC_COMMIT": "1",
            "STRATA_BATCH_PLE_OVERLAP": "1",
            "STRATA_BATCH_QSA_STREAM_OPT": "1",
            "STRATA_BATCH_SIDE_MIXER": "1",
            "STRATA_BATCH_CONCURRENT_READ": "1",
            "STRATA_BATCH_SLOT_RUNS": "1",
            "STRATA_BATCH_SLOT_RUNS_MAX_ACTIVE": str(batch),
            "STRATA_BATCH_MTP_DECODE_OVERLAP": "1",
        })
if kv_res > 0:
    env.update({
        "STRATA_KV_STREAM_FAST": "1",
        "STRATA_KV_HOST_LAZY": "1",
    })
if win_prefill:
    env.update({
        "STRATA_PF_FUSED": "1",
        "STRATA_PF_FUSED_Q8D": "1",
        "STRATA_PF_F16": "2",
        "STRATA_PF_GEMM": "1",
        "STRATA_PA_FAST": "1",
        "STRATA_PF_DM16": "1",
        "STRATA_PF_P1A": "1",
        "STRATA_PF_P1A_L2": "1",
        "STRATA_PF_R16": "1",
        "STRATA_PF_FUSE_INJECT": "1",
        "STRATA_HIP_WMMA": "1",
        "STRATA_SELECT_WMMA": "0" if kv_res > 0 else "1",
        "STRATA_SELECT_ALT_MIN_TOKENS": "0",
    })

import os
lib_dirs = ["$BIN_DIR"] if os.path.exists("$BIN_DIR/libamdhip64.so.7") else []

cfg = {
    "exe": "$BIN_DIR/strata",
    "args": args,
    "cwd": "$CTRL_DIR",
    "tokenizer": "$TOKENIZER_DIR",
    "model_name": "qwen4-35b-a3b-ud-iq4_xs",
    "arch": "qwen4exp_q4_lite",
    "backend": "hip",
    "drafting": "manual",
    "parallel": batch,
    "host": "$HOST",
    "port": int("$PORT"),
    "lib_dirs": lib_dirs,
    "env": env,
    "effort": "$EFFORT",
    "log": "$LOG_PATH",
}
if vision:
    cfg["vision"] = {
        "exe": "$VISION_BIN",
        "mmproj": "$MMPROJ_GGUF",
        "model": "$TRUNK_GGUF",
        "gpu": True,
        "elastic": False,
        "max_tokens": 1024,
    }

with open(cfg_path, "w") as f:
    json.dump(cfg, f, indent=2)
PY

if [ -f "$BIN_DIR/libamdhip64.so.7" ]; then
  export LD_LIBRARY_PATH="$BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
echo "Launching profile=$PROFILE (batch=$BATCH, max_ctx=$MAX_CTX, kv=$KV_FMT, shared_kv=$SHARED_KV_POOL, kv_resident=$KV_RESIDENT, r9700_fast=$R9700_FAST, vision=$VISION, ple_io=$PLE_IO) on ${HOST}:${PORT}"
cd "$CTRL_DIR"
exec "$PYBIN" -m serve.server \
  --engine strata \
  --config "$CONFIG_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  --no-api-key
