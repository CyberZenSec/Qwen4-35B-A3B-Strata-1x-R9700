# Qwen4-35B-A3B on 1× AMD Radeon AI PRO R9700 32 GB — Up to 8 Lanes × 256K (`2.1M` Ctx) + GPU Vision (Strata HIP `gfx1201` + PR `#9165` & `#9169`)

Reproducible recipe for serving **Qwen4-35B-A3B (`UD-IQ4_XS`)** on a **single AMD Radeon AI PRO R9700 32 GB (`gfx1201`, RDNA4, Linux ROCm HIP)** while keeping **100% of MoE experts (`10,240 / 10,240`) resident in VRAM** with zero evictions — from **all-VRAM `6 × 128K` (`228 tok/s` @ `c=6`, `4,216 tok/s` @ `120.5K`)** up to **`6 × 256K` (`1.57M` ctx) / `8 × 256K` (`2.10M` ctx) with resident GPU vision (`951 MiB`, `16` images in `4.21s`)**.

## Verified Results (`1× Radeon AI PRO R9700 32 GB`, `gfx1201`, ROCm `7.0.51831`, Linux)

Engine: **`Strata v0.1.78` (`7db50583b`) + PR `#9165` (`a55ea2820`) + PR `#9169` (`b478816bf`)**, native `gfx1201`, `q4_lite`, `W64` (`STRATA_WINDOW_MAX_T=64`) + `strata-vision-hip`  
Quants: **`UD-IQ4_XS`** trunk (100% GPU, `10,240/10,240` experts) · **`Q8_0`** Engram/PLE (`--ple-io direct`, runs on 32 GB RAM hosts) · **`int8` / `k8v4`** KV · **`DFlash2 Q4_0` + `Q4_0` selector** (`213 MiB`, `--draft-cap 4 --draft-conf 0.10`) + **`W64` suffix draft** · optional **`mmproj-BF16.gguf`** GPU vision (`951 MiB`)

### Winning `100%` GPU-Expert Profiles (`PROFILE=... ./serve.sh`)
| Profile (`PROFILE=`) | Lanes × Ctx (Total) | KV & Hot VRAM | Vision | Solo Code / Prose / JSON | Multi-Lane Agg (`c=4 / 6 / 8`) | Long Prefill & Depth Decode (`ORION-9173402` PASS) | Free VRAM |
|---|---|---|---:|---|---|---|---:|
| **`6x128k-vram`** *(default, fastest all-VRAM)* | `6 × 128K` (**`786K`**) | `int8` **100% VRAM** (`9.28 GiB`) | Text-only | **`161.1`** / `96.4` / `111.9` *(CLI W64: `171.1`)* | **`198.1`** / **`228.0`** (`38.0/lane`) / — | **`4,216 tok/s`** @ 120.5K · **`115.9 tok/s`** dec | `922 MiB` |
| **`6x256k-vision`** *(best balanced + GPU vision)* | `6 × 256K` (**`1.57M`**) | `int8` `48K` hot/lane (`5.60 GiB`) | **GPU (`951 MiB`)** `16` img in **`4.21s`** | **`159.6`** / — / — | `188.8` / **`225.4`** (`37.6/lane`) / — | `905 tok/s` @ 237.7K · **`101.3 tok/s`** dec | `3,938 MiB` |
| **`4x256k-vision`** *(fastest deep 256K + vision)* | `4 × 256K` (**`1.05M`**) | `int8` `96K` hot/lane (`5.67 GiB`) | **GPU (`951 MiB`)** `8` img in **`2.86s`** | **`159.8`** / — / — | **`189.7`** (`47.4/lane`) / — / — | **`2,415 tok/s`** @ 237.7K · **`102.5 tok/s`** dec | `3,370 MiB` |
| **`8x256k-vision`** *(max lanes + 2.1M + vision)* | `8 × 256K` (**`2.10M`**) | `k8v4` `48K` hot/lane (`6.58 GiB`) | **GPU (`951 MiB`)** `8` img in `3.68s` | `148.2` / — / — | `187.3` / `222.7` / **`243.9`** (`30.5/lane`) | `683 tok/s` @ 237.7K · **`104.4 tok/s`** dec | `3,026 MiB` |
| **`8x128k-hot80k`** *(max concurrency text-only)* | `8 × 128K` (**`1.05M`**) | `int8` `80K` hot/lane (`8.54 GiB`) | Text-only | `159.8` / `96.2` / `107.5` | `193.8` / `225.9` / **`247.4`** (`30.9/lane`) | **`2,967 tok/s`** @ 120.5K · **`110.8 tok/s`** dec | `2,152 MiB` |

*All 5 profiles keep **`10,240 / 10,240` (100%)** GPU-resident experts, pass `ORION-9173402` mid-haystack needle retrieval, and (when vision is enabled) run `strata-vision-hip` strictly on GPU (`vision_cpu_fallback: false`, color-position accuracy check **PASS**).*

### Upstream `gfx12` PR Speedups (100% Bit-Exact Greedy Parity)

1. **[Niko1221/Strata#9165](https://github.com/Niko1221/Strata/pull/9165)** — Linux `gfx12` `STRATA_ROUTE_WIN=1` + `STRATA_Q8_PACKED=1` + 9-switch `parallel_stack_table`:
   - **Solo CLI (`n=3` interleaved medians, `5/5` bit-exact):** `struct_json` `123.7 → 140.3` (`+13.4%`), `code` `123.1 → 138.3` (`+12.3%`), `hard_prose` `107.2 → 118.2` (`+10.3%`), `w64_edit` `140.8 → 166.3` (`+18.1%`), `code (conf=0.15)` `129.7 → 149.8 tok/s` (`+15.5%`).
   - **Clean `6 × 128K` (`10,240/10,240` experts) serve A/B:**

| Config (`6 × 128K` all-VRAM `int8`, `10,240` experts) | `c=1` Code | `c=4` Agg | `c=6` Agg |
|---|---:|---:|---:|
| Stock `main` (`7db50583b`) | `130.1 tok/s` | `142.2 tok/s` (`35.6/lane`) | `153.1 tok/s` (`25.5/lane`) |
| **PR `#9165` defaults** | **`149.0 tok/s` (`+14.5%`)** | **`187.1 tok/s` (`+31.6%`)** | **`213.1 tok/s` (`+39.2%`)** |
| **PR `#9165` + `EXTRA_BATCH=1`** *(0 extra VRAM)* | `148.8 tok/s` (`+14.4%`) | **`198.1 tok/s` (`+39.3%`)** | **`228.0 tok/s` (`+48.9%`)** |

2. **[Niko1221/Strata#9169](https://github.com/Niko1221/Strata/pull/9169)** — Linux `gfx12` DFlash2 auto-defaults (`--draft-cap 4 --draft-conf 0.10`):
   - **Zero-flag DFlash2 CLI (`4/4` bit-exact):** `struct_json` `95.1 → 143.4` (**`+50.8%`**), `code` `111.5 → 156.2` (**`+40.1%`**), `hard_prose` `78.1 → 128.6` (**`+64.8%`**), `w64_edit` `148.5 → 170.7 tok/s` (**`+14.9%`**).
3. **16K Prefill Stack (`WIN_PREFILL=1` + `--prefill auto:16384`):**
   - `--prefill 8192`: `2,766.0 e2e / 3,477.3 kernel tok/s`
   - `--prefill 16384` (stock `gfx12` ceiling): `3,062.4 e2e / 3,956.8 kernel tok/s`
   - `--prefill 16384` + `WIN_PREFILL=1`: **`3,152.3 e2e / 4,132.2 kernel tok/s`** (`+4.4%` over 16K base, exact needle parity).

---

## Why This Recipe Works (The Golden Rule & Key Tricks)

1. **Golden Rule — Never Trade GPU Experts for Extra Hot KV:**
   - Every winning profile above holds **`10,240 / 10,240` (100%)** MoE experts in VRAM (`~18.5 GiB`).
   - Pushing `--kv-resident` too high so experts spill to RAM destroys performance:
     - `6 × 256K` `int8` at `96K` hot KV + vision dropped to `9,391` experts → solo collapsed `159.6 → 102.9 tok/s` (`-35.5%`), `c=6` dropped `225.4 → 197.5 tok/s` (`-12.4%`).
     - `8 × 256K` `k8v4` at `80K` hot KV + vision dropped to `9,562` experts → solo collapsed `148.2 → 112.9 tok/s` (`-23.8%`), `c=8` dropped `243.9 → 222.6 tok/s` (`-8.7%`).
2. **DFlash2 `cap=4`, `conf=0.10` + `dflash2-q4sel.pack` + `--draft-fallback none` (Avoid MTP on `gfx1201`):**
   - Full `T=8` verify windows are disproportionately costly on RDNA4 HIP; capping at `--draft-cap 4 --draft-conf 0.10` yields **`+15%` to `+65%`** faster bit-exact decode.
   - Use `--draft dflash2 --draft-fallback none` — `--draft mtp` currently hits a GPU page fault (`Page not present`) on `gfx1201`.
   - `STRATA_BATCH_DF2=0` keeps full DFlash2 + W64 on solo (`c=1`) requests and disables per-slot drafter duplication during multi-lane batching (`c=2..8`), lifting `c=6` from `~190` to `225–228 tok/s`.
3. **Full `gfx12` Batch Stack (`PR #9165` + `EXTRA_BATCH=1`):**
   - `serve.sh` sets all 9 `parallel_stack_table` switches plus 6 `EXTRA_BATCH` switches (`STRATA_BATCH_ASYNC_COMMIT`, `STRATA_BATCH_PLE_OVERLAP`, `STRATA_BATCH_QSA_STREAM_OPT`, `STRATA_BATCH_SIDE_MIXER`, `STRATA_BATCH_CONCURRENT_READ`, `STRATA_BATCH_SLOT_RUNS`) explicitly — so you get the full **`+48.9%`** `c=6` gain immediately on stock `main` even before PR `#9165` / `#9169` are merged.
4. **Resident GPU Vision (`strata-vision-hip`, `951 MiB`, `elastic: false`):**
   - Set `--vram-reserve-mib 2200` alongside `strata-vision-hip` (`gpu: true, elastic: false`). That keeps the 27-layer `qwen3vl_merger` tower permanently loaded on GPU (`951 MiB`) with zero CPU fallback and `16 × 640×480` images processed end-to-end in **`4.21s` (`263 ms/img`)**.
5. **Works on 32 GB System RAM (`--ple-io direct`):**
   - Unlike 24 GB RTX 3090 setups that lock the `20.3 GiB` `Q8_0` PLE table in RAM, `--ple-io direct` reads PLE directly from NVMe with zero RAM lock, leaving `~23 GiB` RAM free on a 32 GB host for streamed `256K` host KV. (On hosts with `≥ 64 GB` RAM, set `PLE_IO=ram` with `LimitMEMLOCK=infinity`.)

### Memory Budget (`1× Radeon AI PRO R9700 32 GB`)
| Profile | Trunk + 100% Experts | Batch Slots (VRAM) | DFlash2 + W64 | GPU Vision | Free VRAM | Host Pinned KV |
|---|---:|---:|---:|---:|---:|---:|
| `6x128k-vram` | `~18.5 GiB` | `9.28 GiB` (`6 × 1.55`) | `~0.58 GiB` | `0` | **`922 MiB`** | `0 GiB` (all-VRAM) |
| `6x256k-vision` | `~18.5 GiB` | `5.60 GiB` (`6 × 0.93`) | `~0.58 GiB` | `0.93 GiB` | **`3,938 MiB`** | `~15.5 GiB` (lazy) |
| `4x256k-vision` | `~18.5 GiB` | `5.67 GiB` (`4 × 1.42`) | `~0.58 GiB` | `0.93 GiB` | **`3,370 MiB`** | `10.3 GiB` (`4 × 2.58`, lazy) |
| `8x256k-vision` | `~18.5 GiB` | `6.58 GiB` (`8 × 0.82`) | `~0.58 GiB` | `0.93 GiB` | **`3,026 MiB`** | `15.9 GiB` (`8 × 1.99`, lazy) |
| `8x128k-hot80k` | `~18.5 GiB` | `8.54 GiB` (`8 × 1.07`) | `~0.58 GiB` | `0` | **`2,152 MiB`** | `10.3 GiB` (`8 × 1.29`, lazy) |

---

## Step-by-Step Setup

### 1. Hardware & OS Prerequisites
- **GPU:** 1× AMD Radeon AI PRO R9700 32 GB (`gfx1201`, RDNA4)
- **System RAM:** ≥ 32 GB (with `PLE_IO=direct`); ≥ 64 GB if using `PLE_IO=ram`
- **Software:** Linux x86_64 with `amdgpu` kernel driver (Linux 6.8+), Docker (for clean ROCm `7.0` build & optional containerized runtime), Python 3.10+

### 2. Build Native `gfx1201` Wide-64 `strata` + `strata-vision-hip`
```bash
export STRATA_HOME="$HOME/strata-qwen4-r9700"
./build.sh
```
This clones `Niko1221/Strata`, optionally cherry-picks PR `#9165` + `#9169` (`APPLY_GFX12_PRS=1`), and builds both binaries inside `rocm/dev-ubuntu-24.04:7.0-complete`:
- `strata`: `-DSTRATA_ENABLE_HIP=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64 -DCMAKE_HIP_ARCHITECTURES=gfx1201`
- `strata-vision-hip`: `-DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS=gfx1201` (set `BUILD_VISION=0` for text-only)

### 3. Prepare Model Weights & Packs
Place your Qwen4-35B-A3B files under `$STRATA_HOME/models/`:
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

### 4. Launch Server (Host ROCm or ROCm 7.0 Container)
```bash
# Default: 6x128K all-VRAM (fastest text-only: 161 c=1, 228 c=6, 4.2K tok/s @ 120.5K)
./serve.sh

# Best balanced + resident GPU vision: 6x256K (1.57M ctx, 16 img in 4.21s)
PROFILE=6x256k-vision ./serve.sh

# Fastest deep 256K + GPU vision: 4x256K (1.05M ctx, 2.4K tok/s @ 237.7K)
PROFILE=4x256k-vision ./serve.sh

# Max lanes & context + GPU vision: 8x256K k8v4 (2.10M total ctx, 244 tok/s @ c=8)
PROFILE=8x256k-vision ./serve.sh

# Max concurrency text-only: 8x128K int8 80K-hot (247 tok/s @ c=8)
PROFILE=8x128k-hot80k ./serve.sh
```
If your host does not have ROCm 7.0 installed natively, run `serve.sh` inside the same ROCm container:
```bash
docker run --rm -it \
  --device /dev/kfd --device /dev/dri \
  --group-add video --group-add "$(getent group render | cut -d: -f3)" \
  --ipc=host --ulimit memlock=-1:-1 --shm-size 4g \
  -p 18041:18041 \
  -v "$STRATA_HOME:/work" \
  -v "$PWD:/recipe:ro" \
  -e STRATA_HOME=/work \
  -e PROFILE=6x256k-vision \
  rocm/dev-ubuntu-24.04:7.0-complete /recipe/serve.sh
```

For systemd deployment, adapt [systemd/qwen4-strata-r9700.service.example](systemd/qwen4-strata-r9700.service.example).

### 5. Verify & Benchmark
```bash
# Text-only 6-lane check
python3 bench/smoke_r9700.py --url http://127.0.0.1:18041 --lanes 4,6

# Vision + 6-lane check (for 6x256k-vision)
python3 bench/smoke_r9700.py --url http://127.0.0.1:18041 --lanes 4,6 --vision

# 8-lane check (for 8x256k-vision / 8x128k-hot80k)
python3 bench/smoke_r9700.py --url http://127.0.0.1:18041 --lanes 4,6,8 --vision
```

## Related Links
- [Niko1221/Strata](https://github.com/Niko1221/Strata)
- [PR #9165](https://github.com/Niko1221/Strata/pull/9165) (`gfx12` Linux bit-exact `ROUTE_WIN`, `Q8_PACKED`, and 9-switch parallel batch stack)
- [PR #9169](https://github.com/Niko1221/Strata/pull/9169) (`gfx12` Linux DFlash2 auto-defaults `--draft-cap 4 --draft-conf 0.10`)
- Companion NVIDIA recipe: [CyberZenSec/Qwen4-35B-A3B-Strata-1x-RTX-3090](https://github.com/CyberZenSec/Qwen4-35B-A3B-Strata-1x-RTX-3090)

## License
MIT
