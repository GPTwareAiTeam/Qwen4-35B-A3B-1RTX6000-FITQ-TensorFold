#!/usr/bin/env bash
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
#
# Download a FITQ pack and the DFlash2 drafter from Hugging Face.
#
#   ./scripts/fetch.sh --dir ./weights              # the release pack, et4-dt6
#   ./scripts/fetch.sh --dir ./weights --pack et6-dt8
#
# The packs live as folders in GPTware/Qwen4-35B-A3B-FITQ (et3-dt6, et3-dp8, et4-dt6, et4-dp8,
# et4-dt8, et6-dt6, et6-dp8, et6-dt8); the model card there lists net bpw, sizes and sha256 per pack.
# Resumable (curl -C -). HF_TOKEN is sent when set. --verify checks the pinned sha256 of the release
# pack and of the drafter; other packs are verified against the card by hand.
set -euo pipefail

DIR=./weights
VERIFY=0
REV=main
PACK=et4-dt6
while [[ $# -gt 0 ]]; do
  case $1 in
    --dir) DIR=$2; shift 2 ;;
    --pack) PACK=$2; shift 2 ;;
    --revision) REV=$2; shift 2 ;;
    --verify) VERIFY=1; shift ;;
    -h|--help) sed -n '3,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

: "${MODEL_REPO:=GPTware/Qwen4-35B-A3B-FITQ}"
: "${DRAFTER_REPO:=Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake}"

MODEL_FILES=(config.json generation_config.json tokenizer_config.json tokenization_qwen4.py
             tiktoken.model preprocessor_config.json processor_config.json video_preprocessor_config.json
             processing_qwen4.py qwen4_detector.py encoding_qwen4.py fitq_stats.json LICENSE model.fitq)
DRAFTER_FILE=Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake.fitq
DRAFTER_FILES=(config.json README.md "$DRAFTER_FILE" "$DRAFTER_FILE.sha256")

AUTH=()
[[ -n "${HF_TOKEN:-}" ]] && AUTH=(-H "Authorization: Bearer $HF_TOKEN")
fetch() { # repo dir path
  local repo=$1 dir=$2 path=$3
  mkdir -p "$dir/$(dirname "$path")"
  printf 'fetching %s/%s\n' "$repo" "$path"
  curl -fL --retry 5 --retry-delay 5 -C - "${AUTH[@]}" -o "$dir/$path" \
    "https://huggingface.co/$repo/resolve/$REV/$path"
}

MODEL_DIR=$DIR/$PACK
DRAFTER_DIR=$DIR/${DRAFTER_REPO##*/}
for f in "${MODEL_FILES[@]}"; do fetch "$MODEL_REPO" "$MODEL_DIR" "$PACK/$f"; done
for f in "${DRAFTER_FILES[@]}"; do fetch "$DRAFTER_REPO" "$DRAFTER_DIR" "$f"; done

if (( VERIFY )); then
  case $PACK in
    et4-dt6) want=ceb3832ba8e6d59a0b98c08e7e743ba352015169a2f0c58760a5fd5b86f64fbb ;;
    *)       want="" ;;
  esac
  if [[ -n "$want" ]]; then
    printf '%s  %s\n' "$want" "$MODEL_DIR/model.fitq" | sha256sum -c -
  else
    printf 'no pinned sha256 for pack %s; compare with the model card table\n' "$PACK"
  fi
  printf '%s  %s\n' 074424d6f9fcefbb37cdaa0cf7af6b54b9cbb2db77738b01c6a3dad7a432ef0d "$DRAFTER_DIR/$DRAFTER_FILE" \
    | sha256sum -c -
fi
printf 'model:   %s\ndrafter: %s\n' "$MODEL_DIR" "$DRAFTER_DIR"
