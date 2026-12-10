#!/usr/bin/env bash
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
#
# Serve the FITQ pack with the DFlash2 drafter, with the release settings.
#
#   ./scripts/serve.sh --bin ./out/native/bin/tensorfold-native \
#     --pack ./weights/Qwen4-35B-A3B-FITQ-et4-dt6-cbroad \
#     --drafter ./weights/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake
#
# Defaults match the release run: --kv-cache int8 --context 65536 --parallel 16 --prompt-cache-gib 0.
# Pass --gpu N to pin the process to one GPU. Extra arguments after -- go to tensorfold-native serve.
set -euo pipefail

BIN=./out/native/bin/tensorfold-native
PACK=
DRAFTER=
PORT=8080
CONTEXT=65536
PARALLEL=16
KV=int8
PCACHE=0
GPU=
HOST=0.0.0.0
EXTRA=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --bin) BIN=$2; shift 2 ;;
    --pack) PACK=$2; shift 2 ;;
    --drafter) DRAFTER=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --context) CONTEXT=$2; shift 2 ;;
    --parallel) PARALLEL=$2; shift 2 ;;
    --kv-cache) KV=$2; shift 2 ;;
    --prompt-cache-gib) PCACHE=$2; shift 2 ;;
    --host) HOST=$2; shift 2 ;;
    --gpu) GPU=$2; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    -h|--help) sed -n '3,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -x "$BIN" ]] || { echo "no binary at $BIN; run scripts/build.sh" >&2; exit 1; }
[[ -d "$PACK" ]] || { echo "--pack must be the model pack directory" >&2; exit 1; }
args=(serve "$PACK" --host "$HOST" --port "$PORT" --context "$CONTEXT" --parallel "$PARALLEL"
      --kv-cache "$KV" --prompt-cache-gib "$PCACHE")
[[ -n "$DRAFTER" ]] && args+=(--drafter "$DRAFTER") || args+=(--no-drafts)
[[ -n "$GPU" ]] && export CUDA_VISIBLE_DEVICES=$GPU

printf 'exec:'; printf ' %q' "$BIN" "${args[@]}" "${EXTRA[@]}"; printf '\n'
exec "$BIN" "${args[@]}" "${EXTRA[@]}"
