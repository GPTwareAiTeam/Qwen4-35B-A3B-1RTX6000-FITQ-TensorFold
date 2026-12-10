#!/usr/bin/env bash
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
#
# Download the FITQ model pack and the DFlash2 drafter from Hugging Face.
#
#   MODEL_REPO=<org>/Qwen4-35B-A3B-FITQ-et4-dt6-cbroad \
#   DRAFTER_REPO=<org>/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake \
#   ./scripts/fetch.sh --dir ./weights
#
# Resumable (curl -C -). HF_TOKEN is sent when set. SHA-256 of model.fitq and the drafter file is
# checked against the values printed by the release notes when --verify is passed.
set -euo pipefail

DIR=./weights
VERIFY=0
REV=main
while [[ $# -gt 0 ]]; do
  case $1 in
    --dir) DIR=$2; shift 2 ;;
    --revision) REV=$2; shift 2 ;;
    --verify) VERIFY=1; shift ;;
    -h|--help) sed -n '3,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

: "${MODEL_REPO:?set MODEL_REPO to the Hugging Face repo id of the FITQ pack}"
: "${DRAFTER_REPO:?set DRAFTER_REPO to the Hugging Face repo id of the drafter}"

MODEL_FILES=(config.json generation_config.json tokenizer_config.json tokenization_qwen4.py
             tiktoken.model preprocessor_config.json processor_config.json video_preprocessor_config.json
             processing_qwen4.py qwen4_detector.py encoding_qwen4.py fitq_stats.json LICENSE model.fitq)
DRAFTER_FILES=(config.json LICENSE model.fitq)

AUTH=()
[[ -n "${HF_TOKEN:-}" ]] && AUTH=(-H "Authorization: Bearer $HF_TOKEN")
fetch() { # repo dir file
  local repo=$1 dir=$2 file=$3
  mkdir -p "$dir/$(dirname "$file")"
  printf 'fetching %s/%s\n' "$repo" "$file"
  curl -fL --retry 5 --retry-delay 5 -C - "${AUTH[@]}" -o "$dir/$file" \
    "https://huggingface.co/$repo/resolve/$REV/$file"
}

MODEL_DIR=$DIR/${MODEL_REPO##*/}
DRAFTER_DIR=$DIR/${DRAFTER_REPO##*/}
for f in "${MODEL_FILES[@]}"; do fetch "$MODEL_REPO" "$MODEL_DIR" "$f"; done
for f in "${DRAFTER_FILES[@]}"; do fetch "$DRAFTER_REPO" "$DRAFTER_DIR" "$f"; done

if (( VERIFY )); then
  printf '%s  %s\n' ceb3832ba8e6d59a0b98c08e7e743ba352015169a2f0c58760a5fd5b86f64fbb "$MODEL_DIR/model.fitq" \
    | sha256sum -c -
  printf '%s  %s\n' 074424d6f9fcefbb37cdaa0cf7af6b54b9cbb2db77738b01c6a3dad7a432ef0d "$DRAFTER_DIR/model.fitq" \
    | sha256sum -c -
fi
printf 'model:   %s\ndrafter: %s\n' "$MODEL_DIR" "$DRAFTER_DIR"
