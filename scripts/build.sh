#!/usr/bin/env bash
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
#
# Apply the release patch to a TensorFold checkout and build tensorfold-native.
#
#   ./scripts/build.sh --tensorfold ../TensorFold --cuda /usr/local/cuda --out ../out
#
# Steps: verify the checkout is clean and at the patch base, git apply --check, apply, build,
# print the binary path and its sha256. Use --reset to discard a previous apply and start over.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

TF=./tensorfold
CUDA=${CUDA_HOME:-/usr/local/cuda}
OUT=./out
JOBS=0
RESET=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --tensorfold) TF=$2; shift 2 ;;
    --cuda)       CUDA=$2; shift 2 ;;
    --out)        OUT=$2; shift 2 ;;
    --jobs)       JOBS=$2; shift 2 ;;
    --reset)      RESET=1; shift ;;
    -h|--help)    sed -n '3,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -f patches/TENSORFOLD_BASE_COMMIT ]] || { echo "missing patches/TENSORFOLD_BASE_COMMIT" >&2; exit 1; }
BASE=$(tr -d '[:space:]' < patches/TENSORFOLD_BASE_COMMIT)
PATCH=$PWD/patches/tensorfold-qwen4-fitq-sm120.patch
[[ -d "$TF/.git" ]] || { echo "--tensorfold must be a git clone of https://github.com/ashhart/TensorFold" >&2; exit 1; }
[[ -x "$CUDA/bin/nvcc" ]] || { echo "no nvcc under $CUDA/bin; pass --cuda" >&2; exit 1; }
git -C "$TF" cat-file -e "$BASE^{commit}" 2>/dev/null ||
  { echo "patch base $BASE is not in $TF (fetch it: git -C $TF fetch origin $BASE)" >&2; exit 1; }

if (( RESET )); then
  git -C "$TF" reset --hard -q "$BASE"
  git -C "$TF" clean -fdq
fi
if [[ -n "$(git -C "$TF" status --porcelain)" ]]; then
  echo "$TF has local changes; pass --reset to restore $BASE" >&2
  exit 1
fi

HEAD=$(git -C "$TF" rev-parse HEAD)
if [[ "$HEAD" != "$BASE" ]]; then
  echo "checkout is $HEAD, patch base is $BASE; checking out the base commit" >&2
  git -C "$TF" checkout -q --detach "$BASE"
fi

if git -C "$TF" apply --check "$PATCH" 2>/dev/null; then
  git -C "$TF" apply --whitespace=nowarn "$PATCH"
  echo "applied $(basename "$PATCH") on $BASE"
elif git -C "$TF" apply --check -R "$PATCH" 2>/dev/null; then
  echo "patch already applied on $BASE"
else
  echo "patch does not apply to $BASE; the checkout is not at the patch base" >&2
  exit 1
fi

ZIG_VERSION=$(cat "$TF/.zig-version" 2>/dev/null || echo "0.17.0")
command -v zig >/dev/null || { echo "zig $ZIG_VERSION not found in PATH" >&2; exit 1; }
[[ "$(zig version)" == "$ZIG_VERSION" ]] || echo "warning: zig $(zig version), release used $ZIG_VERSION" >&2

args=(-Dnvcc="$CUDA/bin/nvcc" -Dsm=120 -Dcpu=x86_64_v3 -Doptimize=fast -Dstrip=true)
(( JOBS > 0 )) && args+=(-j"$JOBS")
(cd "$TF" && zig build "${args[@]}" native)

BIN=$TF/zig-out/native/bin/tensorfold-native
[[ -x "$BIN" ]] || { echo "build finished but $BIN is missing" >&2; exit 1; }
mkdir -p "$OUT"; cp -f "$BIN" "$OUT/native/bin/tensorfold-native" 2>/dev/null || {
  mkdir -p "$OUT/native/bin"; cp -f "$BIN" "$OUT/native/bin/tensorfold-native"; }
echo "binary: $OUT/native/bin/tensorfold-native"
sha256sum "$OUT/native/bin/tensorfold-native"
echo "release binary sha256: ee071fa9114ff0f63049f4d6eb8bb3da37be0f0dbb80bb533c28fb370e837427 (out-final27, for reference)"
