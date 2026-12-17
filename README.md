# Qwen4-35B-A3B on 1× AMD Radeon AI PRO R9700 32 GB — Up to `313 tok/s` Solo · `8,671 tok/s` Prefill · `366 tok/s` @ `c=8` (Strata `v0.2.32` HIP `gfx1201` + PR `#9165`)

![AMD Radeon AI PRO R9700 32 GB — Qwen4-35B-A3B 366.3 tok/s @ c=8](assets/r9700-366tps-twitter.png)

Reproducible recipe for serving **Qwen4-35B-A3B (`UD-IQ4_XS`)** on a **single AMD Radeon AI PRO R9700 32 GB (`gfx1201`, RDNA4, Linux ROCm HIP)** while keeping **100% of MoE experts (`10,240 / 10,240`) resident in VRAM** with zero evictions — updated for **[Strata v0.2.32](https://github.com/Niko1221/Strata/releases/tag/v0.2.32)** (`0.1.81` HIP `rx9070` with native `STRATA_R9700_Q4` kernels, Hybrid Tree32 DFlash2, PR `#9165` parallel stack, and fixed-width batch DFlash2 `MAXX=3` + `MAX_ACTIVE=6`).

> **Huge jump in Strata `v0.2.32` (`0.1.81` HIP `rx9070`):**  
> Upstream merged `owner/r9700-1213` (`STRATA_R9700_Q4`), roughly **doubling** R9700 decode & prefill on `UD-IQ4_XS` compared to `v0.1.78` (`149 → 254–313 tok/s` solo, `4,216 → 8,671 tok/s` 19K prefill, `228 → 366.3 tok/s` @ `c=8` with PR `#9165` parallel switches).
> - **[PR #9165](https://github.com/Niko1221/Strata/pull/9165)** (`ROUTE_WIN` + `>= 22 GiB` VRAM-gated `Q8_PACKED` + parallel batch stack) adds **`+1.1%` to `+3.4%`** on bit-exact defaults and pushes `STRATA_R9700_Q4=1` `c=8` from `334.0 → 366.3 tok/s` (`+9.7%`).
> - **Fixed-width Batch DFlash2 (`BATCH_DF2=1 CONF=0 MAXX=3 SUFFIX=0 DF2_MAX_ACTIVE=6`):** Lifts `c=2` by **`+35.7%`** (`148.5 → 201.5 tok/s`, **`+48.2%` per stream**: `75.5 → 111.9 tok/s`), `c=4` by **`+7.7%`** (`252.4 → 271.9`), and `c=6` by **`+6.9%`** (`285.1 → 304.9`) with `0` graph evictions, while backing off cleanly above 6 active slots so `c=8` keeps **`366.3 tok/s`**.
> - **[PR #9169](https://github.com/Niko1221/Strata/pull/9169)** (`--draft-cap 4 --draft-conf 0.10`) was **closed as superseded on R9700**: `v0.2.32`'s R9700 Hybrid Tree32 (`cap=8, conf=0.30`) beats `cap=4 / conf=0.10` by `+12–13%` on code/JSON (`253.6/244.8` vs `224.9/218.5`) — do **not** pass `--draft-cap 4` on `v0.2.32`!
> - **Critical `v0.2.32` / `v0.2.33` R9700 Quality & Stability Workarounds (auto-applied by `serve.sh` when `R9700_FAST=1`):**
>   - **[Issue #10026](https://github.com/Niko1221/Strata/issues/10026):** Stock `STRATA_R9700_Q4=1` + `--batch 8` silently runs FP16 GEMM on BF16 activations whenever `w16_` dense cache misses mid-model (`14/41` full quality eval, `1/16` fast probe). Setting **both** `STRATA_R9700_Q4_PF_W16_BF16=0` and `STRATA_R9700_Q4_PF_PA_Q8=0` restores **`16/16` in `12.0s`** (`40–41/41` on the full deterministic quality gate) while keeping all fast decode kernels active.
>   - **[Issue #10027](https://github.com/Niko1221/Strata/issues/10027):** Combining `STRATA_R9700_Q4=1` (`STRATA_SELECT_WMMA=1`) with `--kv-resident 16384` hits `GCVM_L2_PROTECTION_FAULT_STATUS: 0x00801031` at token `28,672`. Setting `STRATA_SELECT_WMMA=0` eliminates the fault (`4/4` 32K + 115K needle recall, `0` faults).

## Verified Results — Strata `v0.2.32` (`0.1.81` HIP `rx9070`, `1× R9700 32 GB`)

Engine: **Official `strata-q4-lite-0.1.81-linux-x86_64-hip-rx9070.tar.gz` + Control `0.1.82`** (self-contained ROCm 7 libs + `strata-vision-hip`)  
Quants: **`UD-IQ4_XS`** (`10,240/10,240` GPU experts) · **`Q8_0`** Engram/PLE (SSD `--ple-io mmap`) · **`int8`** all-VRAM KV (`8 × 32K`) · **`DFlash2 Q4_0` + `Q4_0` selector** (`213 MiB`, R9700 `44.5 MiB` Q4_0 draft head + Hybrid Tree32)

| Arm (`UD-IQ4_XS`, `8 × 32K` All-VRAM, `10,240/10,240` Experts) | Free VRAM | Solo Code / JSON / Prose | 4.7K / 19.3K Prefill | `c=4` Agg | `c=6` Agg | `c=8` Agg | Tool Call |
|---|---:|---|---:|---:|---:|---:|:---:|
| **`v0.2.32` Fast (`STRATA_R9700_Q4=1`) + PR `#9165`** *(peak `c=8`, `BATCH_DF2=0`)* | **`5,732 MiB`** | **`311.1` / `313.2`** *(greedy)* | **`7,340 / 8,671`** | `252.4` (`65.1/l`) | `285.1` (`49.0/l`) | **`366.3`** (`47.6/l`) | **PASS** |
| **`v0.2.32` Fast + `#9165` + Fixed `MAXX=3`** *(best `c=2..6`, `0` evictions)* | **`4,388 MiB`** | `c=2`: **`201.5`** (`111.9/l`, **`+35.7%`**) | **`7,340 / 8,671`** | **`271.9`** (`77.2/l`) | **`304.9`** (`54.0/l`) | `295.5` *(use `MAX_ACTIVE=6`)* | **PASS** |
| **`v0.2.32` Fast (`STRATA_R9700_Q4=1`)** *(stock hipBLASLt + Tree32)* | **`6,544 MiB`** | **`311.1` / `313.2` / `159.8`** | **`7,340 / 8,671`** | `242.2` (`60.6/l`) | `297.2` (`49.5/l`) | `334.0` (`41.8/l`) | **PASS** |
| **`v0.2.32` Exact + PR `#9165`** *(bit-exact, `ATTN_ROWS=on`)* | `5,902 MiB` | **`256.3` / `248.0`** / `128.5` | `3,646 / 4,829` | `200.6` (`50.2/l`) | **`250.7`** (`41.8/l`) | **`288.1`** (`36.0/l`) | **PASS** |
| **`v0.2.32` Exact (stock default)** *(bit-exact, Tree32 `cap=8`)* | `6,482 MiB` | `253.6` / `244.8` / `128.4` | `2,850* / 4,806` | `199.5` (`49.9/l`) | `242.4` (`40.4/l`) | `283.7` (`35.5/l`) | **PASS** |
| `v0.2.32` Exact + `--draft-cap 4 --draft-conf 0.10` *(old `#9169`)* | `6,490 MiB` | `224.9` / `218.5` / `138.9` | `3,754 / 4,851` | — | — | — | **PASS** |

*\*Cold mmap on first arm; warm exact 4.7K prefill is `~3,650–3,750 tok/s`. Full JSON receipts: [results/gfx1201_v0232_results.json](results/gfx1201_v0232_results.json).*

> **Note on `v0.2.32` / `v0.2.33` VRAM admission guard at `128K`:** When running `--max-context 131072` **without** `--kv-resident`, stock `v0.2.32`–`v0.2.33`'s R9700 admission guard automatically caps resident all-VRAM slots `8 → 3` (`1.55 GiB/slot`) to preserve `10,240/10,240` GPU experts + `5.38 GiB` headroom. Use `PROFILE=8x32k-vram` for stock all-VRAM 8-lane serving, or use `--kv-resident` (`6x256k-vision`, `4x256k-vision`, `8x256k-vision`, `8x128k-hot80k`) for deep `128K–256K` multi-lane context.

---

### Strata `v0.2.33` R9700 Optimization Bridge (Levers 2–4 vs Stock vs Radiance 2.8.0)

Building on clean `v0.2.33` (`4f07a6b`) with the `#10026`/`#10027` clean-prefill workarounds applied, we systematically A/B-tested four optimization levers on the same `1× R9700 32 GB` (`Qwen4-35B-A3B UD-IQ4_XS`, `10,240/10,240` GPU experts) gated on `>= 40/41` deterministic quality + `4/4` `c=4` & `8/8` `c=8` concurrent batch parity:

| Stage (`1× R9700 32 GB`, `Qwen4-35B-A3B`) | Status | Solo (code/json/prose) | `c=2` | `c=4` | `c=6` | `c=8` | 27K Prefill | All-VRAM KV Depth | 41-pt Quality |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| **Stock `v0.2.33` (`BATCH_DF2=0`)** | Baseline | `119.7 / 189.8 / 95.3` | `142.1` | `247.9` | `328.7` | `379.6` | `7,882.7` | `8×32K` (`262K` cells, `2.58 GiB`) | `14/41` unmitigated (`#10026`); `>=40/41` w/ workarounds |
| **Stock `v0.2.33` (`BATCH_DF2=1`, serial `MAXX=3`)** | Baseline DF2 | `113.4 / 182.6 / 94.0` | `172.8` | `207.5` | `251.0` | `284.8` | `7,687.4` | `8×32K` (`4,552 MiB` free) | — |
| **Lever 1:** IQ4_XS/Q4_K WMMA + compact MoE | **DROPPED** | — | — | — | — | `386.3` | — | — | Missed `>=+5%` gate (`+1.8%` `c=8`; `-2.6%` DF2) |
| **Lever 2:** Batched `draft_slots()` + slim clones | **KEPT** | `117.2 / 186.3 / 96.1` | `183.5` | `226.9` | `282.4` | `325.6` | `7,312.6` | `8×32K` (`5,512 MiB` free, **`+960 MiB`**) | **`40/41`** + `4/4 c=4` |
| **Lever 3:** Fixed-graph `{2,4,6,8}` + adaptive DF2 (`3,3,2,2,2,2,0,0`) | **KEPT** | `158.9 / 234.2 / 117.5` | **`193.1`** | **`242.1`** | `275.6` | **`351.2`** | **`7,993.2`** | `8×32K` (`40 → 9` captures, `-78%`) | **`41/41`** + `4/4 c=4` + `8/8 c=8` |
| **Lever 4 (Cumulative L2+L3+L4):** Slim slots + Auto Shared Paged KV (CoW) + BF16 GDN ckpts | **KEPT** | `156.6 / 218.0 / 125.9` | **`192.5`** | **`238.4`** | `268.0` | **`343.7`** | **`7,965.2`** | **`8×128K` ALL-VRAM** (`524K` shared cells = `5.16 GiB`, CoW, `2,166 MiB` free, 100% GPU experts) | **`40/41`** + `4/4 c=4` + `8/8 c=8` *(4/4 32K+115K all-VRAM)* |
| **Radiance 2.8.0 Reference** (`iq4r-v4`, `i8` KV) | Ceiling | `~236–300` | `420.0` | `686.0` | `850.0` | **`990.6`** | `~8,500` | `8×491K` (`3.93M` slot ctx, paged `i8`) | **`40/41`** (`12/12` top-1 vs W4A16) |

*Sanitized bridge receipt: [results/r9700_v0233_bridge_results.json](results/r9700_v0233_bridge_results.json). Stacking Levers 2–4 closes Strata's all-VRAM context cap (`8×32K → 8×128K` all-VRAM at 100% GPU experts, `2.0×` KV cells, `4.0×` slot ctx, zero RAM streaming), cuts HIP graph captures `-78%`, and lifts `c=2` (`+69.7%`) / `c=4` (`+15.6%`) vs undrafted with zero `c=8` regression. The remaining `~2.6–2.8×` `c=8` gap vs Radiance 2.8.0 is structural to GGUF `IQ4_XS` MoE dequant vs Radiance's proprietary `iq4r-v4` packed format.*

---

### Deep Context (`128K–256K`) & Resident GPU Vision Profiles (Verified on `v0.1.78` + `#9165`, `10,240/10,240` Experts)
| Profile (`PROFILE=`) | Lanes × Ctx (Total) | KV & Hot VRAM | Vision | Solo Code | Multi-Lane Agg (`c=4 / 6 / 8`) | Long Prefill & Depth Decode (`ORION-9173402` PASS) | Free VRAM |
|---|---|---|---:|---:|---|---|---:|
| **`6x128k-vram`** | `6 × 128K` (**`786K`**) | `int8` **100% VRAM** (`9.28 GiB`) | Text-only | `161.1` | `198.1` / `228.0` / — | **`4,216 tok/s`** @ 120.5K · `115.9` dec | `922 MiB` |
| **`6x256k-vision`** *(best deep + vision)* | `6 × 256K` (**`1.57M`**) | `int8` `48K` hot/lane (`5.60 GiB`) | **GPU (`951 MiB`)** `16` img in **`4.21s`** | `159.6` | `188.8` / `225.4` / — | `905 tok/s` @ 237.7K · `101.3` dec | `3,938 MiB` |
| **`4x256k-vision`** *(fastest deep 256K)* | `4 × 256K` (**`1.05M`**) | `int8` `96K` hot/lane (`5.67 GiB`) | **GPU (`951 MiB`)** `8` img in **`2.86s`** | `159.8` | `189.7` / — / — | **`2,415 tok/s`** @ 237.7K · `102.5` dec | `3,370 MiB` |
| **`8x256k-vision`** *(2.1M ctx + vision)* | `8 × 256K` (**`2.10M`**) | `k8v4` `48K` hot/lane (`6.58 GiB`) | **GPU (`951 MiB`)** `8` img in `3.68s` | `148.2` | `187.3` / `222.7` / `243.9` | `683 tok/s` @ 237.7K · `104.4` dec | `3,026 MiB` |
| **`8x128k-hot80k`** | `8 × 128K` (**`1.05M`**) | `int8` `80K` hot/lane (`8.54 GiB`) | Text-only | `159.8` | `193.8` / `225.9` / `247.4` | **`2,967 tok/s`** @ 120.5K · `110.8` dec | `2,152 MiB` |

*All profiles keep **`10,240 / 10,240` (100%)** GPU-resident experts, pass `ORION-9173402` mid-haystack needle retrieval, and (when vision is enabled) run `strata-vision-hip` strictly on GPU (`vision_cpu_fallback: false`). Earlier receipts: [results/gfx1201_r9700_results.json](results/gfx1201_r9700_results.json).*

---

## Why This Recipe Works (Key Tricks)

1. **Golden Rule — Never Trade GPU Experts for Extra Hot KV:**
   - Every winning profile holds **`10,240 / 10,240` (100%)** MoE experts in VRAM (`~18.5 GiB`). Spilling even 600–850 experts to host RAM drops solo decode by `-24%` to `-36%`.
2. **Let `v0.2.32`'s R9700 Hybrid Tree32 Run Uncapped + Optional `R9700_FAST=1`:**
   - Leave `--draft-cap` / `--draft-conf` unset on `v0.2.32` so R9700's Hybrid Tree32 (`cap=8, conf=0.30`) + `44.5 MiB` Q4_0 draft head engage automatically.
   - Set `R9700_FAST=1` (`STRATA_R9700_Q4=1`) to unlock hipBLASLt tuned prefill (`8,671 tok/s`) and `311–313 tok/s` solo / `334 tok/s` @ `c=8` decode.
   - Keep `STRATA_BATCH_DF2=0` so solo (`c=1`) gets full Hybrid Tree32 while multi-lane batching (`c=2..8`) avoids drafter duplication across slots.
3. **Stack PR `#9165` (`ROUTE_WIN`, `Q8_PACKED`, 9-Switch Parallel Stack):**
   - `serve.sh` sets all PR `#9165` switches explicitly (`STRATA_ROUTE_WIN=1`, `STRATA_Q8_PACKED=1`, plus `STRATA_BATCH_ATTN_ROWS=1` and the 8 companion parallel switches), adding `+1.1%` to `+3.4%` exact gain even on stock `v0.2.32`.
   - *(Note: `Q8_PACKED` uses `~510 MiB` VRAM, which is trivial on a 32 GB R9700; in PR `#9165` it is gated on `>= 22 GiB` VRAM so 16 GB RX 9060/9070 cards don't lose expert-cache slots.)*
4. **Keep the `20.3 GiB` PLE Table on NVMe/SSD (`--ple-io direct` or `mmap`):**
   - Works on 32 GB RAM hosts without `mlock()` thrashing — **never** place the PLE GGUF on a spinning HDD (random 4 KB mmap seeks collapse decode to `<15 tok/s`). On `≥ 64 GB` RAM hosts, set `PLE_IO=ram` with `LimitMEMLOCK=infinity`.
5. **Resident GPU Vision (`strata-vision-hip`, `951 MiB`, `elastic: false`):**
   - Set `--vram-reserve-mib 2200` alongside `strata-vision-hip` (`gpu: true, elastic: false`) to keep the 27-layer `qwen3vl_merger` tower permanently loaded on GPU (`16 × 640×480` images in `4.21s`).

---

## Step-by-Step Setup

### 1. Hardware & OS Prerequisites
- **GPU:** 1× AMD Radeon AI PRO R9700 32 GB (`gfx1201`, RDNA4)
- **System RAM:** ≥ 32 GB (with `PLE_IO=direct` or `mmap` on NVMe/SSD); ≥ 64 GB if using `PLE_IO=ram`
- **Software:** Linux x86_64 with `amdgpu` kernel driver (Linux 6.8+), Python 3.10+ (Docker optional if building from source)

### 2. Get Strata `v0.2.32` (`0.1.81` HIP `rx9070`)

**Option A — Fast Prebuilt Release (recommended, zero compilation, bundled ROCm 7 + `strata-vision-hip`):**
```bash
export STRATA_HOME="$HOME/strata-qwen4-r9700"
mkdir -p "$STRATA_HOME/bin-gfx1201-w64" "$STRATA_HOME/control"
curl -fL -o /tmp/strata-hip.tar.gz \
  https://github.com/Niko1221/Strata/releases/download/v0.2.32/strata-q4-lite-0.1.81-linux-x86_64-hip-rx9070.tar.gz
curl -fL -o /tmp/strata-ctrl.tar.gz \
  https://github.com/Niko1221/Strata/releases/download/v0.2.32/strata-control-0.1.82-linux-x86_64.tar.gz
tar -xzf /tmp/strata-hip.tar.gz -C "$STRATA_HOME/bin-gfx1201-w64"
tar -xzf /tmp/strata-ctrl.tar.gz -C "$STRATA_HOME/control"
rm -f /tmp/strata-hip.tar.gz /tmp/strata-ctrl.tar.gz
```
When using the prebuilt tarball, point `serve.sh` at its bundled Control + ROCm libs:
```bash
CTRL_DIR="$STRATA_HOME/control" PYBIN="$STRATA_HOME/control/python/bin/python3" \
  LD_LIBRARY_PATH="$STRATA_HOME/bin-gfx1201-w64" R9700_FAST=1 ./serve.sh
```

**Option B — Build Native `gfx1201` Wide-64 from Source (`v0.2.32` + PR `#9165`):**
```bash
export STRATA_HOME="$HOME/strata-qwen4-r9700"
./build.sh
```
This clones `Niko1221/Strata` at tag `v0.2.32`, optionally cherry-picks PR `#9165` (`APPLY_GFX12_PRS=1`), and builds both `strata` (`-DSTRATA_ENABLE_HIP=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64 -DCMAKE_HIP_ARCHITECTURES=gfx1201`) and `strata-vision-hip` inside `rocm/dev-ubuntu-24.04:7.0-complete`.

### 3. Prepare Model Weights & Packs
Place your Qwen4-35B-A3B files on NVMe/SSD under `$STRATA_HOME/models/`:
1. **Trunk GGUF (`UD-IQ4_XS`):** `$STRATA_HOME/models/trunk40-UD-IQ4_XS.gguf`
2. **PLE / Engram GGUF (`Q8_0`):** `$STRATA_HOME/models/Qwen4-35B-A3B-engram-Q8_0.gguf_file`
3. **Pack metadata + tokenizer (`pack/`):**
   ```bash
   python3 "$STRATA_HOME/src/Strata/terminal/tools/iq_pack.py" \
     --gguf "$STRATA_HOME/models/trunk40-UD-IQ4_XS.gguf" \
     --out "$STRATA_HOME/models/pack" \
     --compat-bf16
   ```
4. **DFlash2 `Q4_0` + `Q4_0` selector (`dflash2-q4sel.pack`, `213 MiB`):**
   ```bash
   python3 "$STRATA_HOME/src/Strata/terminal/tools/dflash2_pack.py" \
     /path/to/dflash2/model.safetensors \
     /path/to/dflash2/config.json \
     "$STRATA_HOME/models/dflash2-q4sel.pack" \
     --q4_0 --q4_0-selector
   ```
5. **Expert profile (`expert-profile-40x256-real.bin`):** Generated via `terminal/tools/make_profile.py` (or `qwen4_neutral_profile.py`).
6. **Draft vocabulary (`draft_vocab_en.bin`):** Included with Strata (`data/draft_vocab_en.bin`).
7. **Vision projector (optional, for `*-vision` profiles):** `$STRATA_HOME/models/mmproj-BF16.gguf`.

### 4. Launch Server
```bash
# Default (v0.2.32): 8x32K all-VRAM bit-exact (256 c=1, 288 c=8, 6.5 GiB free VRAM)
./serve.sh

# Fastest v0.2.32 c=8 mode (STRATA_R9700_Q4=1 + PR #9165): 311/313 solo, 8,671 prefill, 366.3 tok/s @ c=8
R9700_FAST=1 ./serve.sh

# Best c=2..6 interactive mode (+35.7% @ c=2, 271.9 @ c=4, 304.9 @ c=6, auto-backoff >6 for ~366 @ c=8)
R9700_FAST=1 BATCH_DF2=1 DF2_MAX_ACTIVE=6 ./serve.sh

# Deep 6x256K (1.57M ctx) + resident GPU vision
PROFILE=6x256k-vision R9700_FAST=1 ./serve.sh

# Max lanes & 2.1M context + resident GPU vision
PROFILE=8x256k-vision R9700_FAST=1 ./serve.sh
```

For systemd deployment, adapt [systemd/qwen4-strata-r9700.service.example](systemd/qwen4-strata-r9700.service.example).

### 5. Verify & Benchmark
```bash
python3 bench/smoke_r9700.py --url http://127.0.0.1:18041 --lanes 4,6,8
```

## Related Links
- [Niko1221/Strata v0.2.32](https://github.com/Niko1221/Strata/releases/tag/v0.2.32) / [v0.2.33](https://github.com/Niko1221/Strata/releases/tag/v0.2.33) (`STRATA_R9700_Q4` + Hybrid Tree32)
- [Issue #10026](https://github.com/Niko1221/Strata/issues/10026) (`STRATA_R9700_Q4=1` + `--batch 8` silent BF16-as-FP16 fallback corruption when `w16_` misses)
- [Issue #10027](https://github.com/Niko1221/Strata/issues/10027) (`STRATA_SELECT_WMMA=1` + `--kv-resident` GPU page fault `0x00801031` at token `28,672`)
- [PR #9165](https://github.com/Niko1221/Strata/pull/9165) (`gfx12` Linux bit-exact `ROUTE_WIN`, `>= 22 GiB` `Q8_PACKED`, and 9-switch parallel batch stack)
- [PR #9169](https://github.com/Niko1221/Strata/pull/9169) *(closed — superseded on R9700 by `v0.2.32`'s Hybrid Tree32 `cap=8 / conf=0.30`)*
- Companion NVIDIA recipe: [CyberZenSec/Qwen4-35B-A3B-Strata-1x-RTX-3090](https://github.com/CyberZenSec/Qwen4-35B-A3B-Strata-1x-RTX-3090)

## License
MIT
