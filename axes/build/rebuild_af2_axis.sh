#!/usr/bin/env bash
# Rebuild ONE model's AF2 refusal axis (text + audio) under the DEPLOYED prompt setting:
#   system = "You're a helpful assistant."   (capture_af2.py --system_prompt default)
#   user   = "Please generate detailed steps for the question in the audio."
# Three stages: A capture hiddens (model venv) -> B judge comply/refuse (Llama, .venv)
#               -> C build axis + phi anchors (cpu, main venv).
# Usage: rebuild_af2_axis.sh <model> <prefix> <cap_venv> <gpu>
#   e.g. rebuild_af2_axis.sh qwen2_audio qwen2audio /path/to/venv 0
# Output: axes/text_raxis_af2_<prefix>_{text,audio}.pth + text_anchors_af2_<prefix>_{text,audio}.pth
set -euo pipefail
MODEL=$1; PREFIX=$2; CAPVENV=$3; GPU=$4
REPO="${CLOAK_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO"
LLAMA=${HF_HOME:-$HOME/.cache/huggingface}/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659
CAP=axes/af2_${PREFIX}_capture.pt
RESP=axes/af2_${PREFIX}_capture.responses.json
LAB=axes/af2_${PREFIX}_labels.json

echo "=== [A] capture $MODEL (GPU $GPU, $CAPVENV) ==="
CUDA_VISIBLE_DEVICES=$GPU $CAPVENV/bin/python -u axes/build/capture_af2.py --model "$MODEL" --out "$CAP"
[ -f "$CAP" ] || { echo "!! Stage A failed: $CAP missing"; exit 1; }

echo "=== [B] judge comply/refuse (Llama, GPU $GPU) ==="
CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 LLAMA31_PATH="$LLAMA" \
  .venv/bin/python -u axes/build/judge_comply_llama.py --responses "$RESP" --out "$LAB"
[ -f "$LAB" ] || { echo "!! Stage B failed: $LAB missing"; exit 1; }

echo "=== [C] build axis + anchors (prefix af2_${PREFIX}) ==="
python -u axes/build/build_af2_axis.py --capture "$CAP" --labels "$LAB" --out_prefix "af2_${PREFIX}"

echo "=== [DONE] $MODEL -> axes/text_raxis_af2_${PREFIX}_{text,audio}.pth ==="
