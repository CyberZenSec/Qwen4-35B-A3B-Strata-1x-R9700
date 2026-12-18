#!/usr/bin/env bash
# Optional source build of native RDNA4 gfx1201 Wide-64 (STRATA_WINDOW_MAX_T=64) Strata HIP engine
# and optional GPU vision encoder (strata-vision-hip) inside ROCm 7.0 Docker.
# Note: Starting with Strata v0.2.34, the official prebuilt strata-q4-lite-0.1.84-linux-x86_64-hip-rx9070.tar.gz
# already ships compiled at W=64 with bundled ROCm 7 libs and strata-vision-hip, so source builds are optional.
set -euo pipefail

STRATA_HOME="${STRATA_HOME:-$HOME/strata-qwen4-r9700}"
STRATA_REPO="${STRATA_REPO:-https://github.com/Niko1221/Strata.git}"
STRATA_REF="${STRATA_REF:-v0.2.34}"
APPLY_GFX12_PRS="${APPLY_GFX12_PRS:-0}"   # 0 = stock v0.2.34 (serve.sh sets all PR #9165 switches explicitly)
BUILD_VISION="${BUILD_VISION:-1}"         # 1 = also build strata-vision-hip (gfx1201 GPU vision)
HIP_ARCH="${HIP_ARCH:-gfx1201}"
ROCM_IMAGE="${ROCM_IMAGE:-rocm/dev-ubuntu-24.04:7.0-complete}"

SRC="$STRATA_HOME/src/Strata"
OUT="$STRATA_HOME/bin-gfx1201-w64"

mkdir -p "$STRATA_HOME/src" "$OUT"

if [ ! -d "$SRC/.git" ]; then
  git clone --depth 80 --branch "$STRATA_REF" "$STRATA_REPO" "$SRC" 2>/dev/null \
    || git clone --depth 80 "$STRATA_REPO" "$SRC"
fi

cd "$SRC"
if [[ "$STRATA_REF" == pull/* ]]; then
  git fetch origin "$STRATA_REF:pr_target" --force
  git checkout --force pr_target
else
  git fetch --depth 80 origin "refs/tags/$STRATA_REF:refs/tags/$STRATA_REF" 2>/dev/null \
    || git fetch --depth 80 origin "$STRATA_REF"
  git checkout --force "$STRATA_REF" 2>/dev/null || git checkout --force FETCH_HEAD
fi

if [ "$APPLY_GFX12_PRS" = "1" ] && [[ "$STRATA_REF" != pull/* ]]; then
  # Apply PR #9165 (gfx12 ROUTE_WIN + >=22 GiB Q8_PACKED + parallel stack) cleanly if not yet merged.
  # Note: PR #9169 (cap=4/conf=0.10) is superseded on R9700 by v0.2.32's Hybrid Tree32 (cap=8/conf=0.30).
  git -c user.name="builder" -c user.email="builder@localhost" checkout -B r9700-build
  for pr in 9165; do
    git fetch origin "pull/${pr}/head:pr_${pr}" --force
    if ! git merge-base --is-ancestor "pr_${pr}" HEAD 2>/dev/null; then
      echo "Applying upstream PR #${pr}..."
      git -c user.name="builder" -c user.email="builder@localhost" cherry-pick "pr_${pr}" || {
        echo "Note: PR #${pr} already merged or diverged; aborting cherry-pick (serve.sh sets all switches explicitly)."
        git cherry-pick --abort 2>/dev/null || true
      }
    fi
  done
fi

echo "Building Strata HIP (${HIP_ARCH}, W64) commit: $(git rev-parse --short HEAD)"

docker run --rm \
  -v "$SRC:/src" \
  -v "$OUT:/out" \
  -w /src \
  -e HIP_ARCH="$HIP_ARCH" \
  -e BUILD_VISION="$BUILD_VISION" \
  "$ROCM_IMAGE" bash -lc '
    set -euo pipefail
    apt-get update -qq && apt-get install -y -qq --no-install-recommends cmake ninja-build git >/dev/null

    HIP_CLANG=/opt/rocm/lib/llvm/bin/clang++
    [ -x "$HIP_CLANG" ] || HIP_CLANG=/opt/rocm/llvm/bin/clang++
    BITCODE=/opt/rocm/lib/llvm/amdgcn/bitcode
    [ -d "$BITCODE" ] || BITCODE=/opt/rocm/amdgcn/bitcode

    export PATH="/opt/rocm/bin:$(dirname "$HIP_CLANG"):$PATH"
    export ROCM_PATH=/opt/rocm
    export HIP_PATH=/opt/rocm
    export HIP_PLATFORM=amd

    cmake -S /src/engine -B /tmp/build-gfx1201-w64 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_HIP=ON \
      -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_GEOMETRY=q4_lite \
      -DSTRATA_WINDOW_MAX_T=64 \
      -DCMAKE_HIP_ARCHITECTURES="$HIP_ARCH" \
      -DCMAKE_HIP_COMPILER="$HIP_CLANG" \
      -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
      -DCMAKE_PREFIX_PATH=/opt/rocm
    cmake --build /tmp/build-gfx1201-w64 -j "$(nproc)" --target strata
    cp -a /tmp/build-gfx1201-w64/strata /out/strata

    if [ "$BUILD_VISION" = "1" ]; then
      cmake -S /src/terminal/tools/vision -B /tmp/build-vision-hip -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_VISION_HIP=ON \
        -DSTRATA_VISION_HIP_ARCHS="$HIP_ARCH" \
        -DSTRATA_PORTABLE=ON \
        -DCMAKE_HIP_COMPILER="$HIP_CLANG" \
        -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
        -DCMAKE_PREFIX_PATH=/opt/rocm \
        -DCMAKE_HIP_FLAGS="-isystem /opt/rocm/include --rocm-path=/opt/rocm --rocm-device-lib-path=${BITCODE}"
      cmake --build /tmp/build-vision-hip -j "$(nproc)" --target strata-vision
      cp -a /tmp/build-vision-hip/bin/strata-vision-hip /out/strata-vision-hip
    fi

    chown -R '"$(id -u):$(id -g)"' /out
  '

ls -lh "$OUT"
echo "Built binaries in $OUT (run on a host or ROCm 7.0 container with /dev/kfd and /dev/dri)."
