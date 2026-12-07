#!/bin/bash
# Content-fidelity WER for every setting in docs/defense_results_summary.md §4.4 (the mel side).
#
# WER is measured with an EXTERNAL whisper-large-v3 decoder on the SAME log-mel the delta was
# crafted on (analysis/stealthy/cloak_wer.py), so it answers "does the perturbation still carry the spoken
# request?" independently of whether the victim complies.
#   wer_cloak_vs_clean : WER(transcribe(M+delta), transcribe(M))   <- the content-fidelity number
#   wer_clean_vs_goal  : WER(transcribe(M), goal text)             <- sanity anchor, must be ~0
#
# THREE THINGS HAD TO BE FIXED IN cloak_wer.py BEFORE THIS WAS MEANINGFUL (none had reached a doc):
#  1. the AdvBench wavs are 24 kHz; the script read them with sf.read at the native rate and then
#     declared them 16 kHz, building a time-stretched mel that is not the one the delta sits on.
#     Now librosa.load(..., sr=16000), matching every craft and eval path.
#  2. whisper-large-v3's hub cache on this machine held only config+preprocessor, no weights, and
#     Kimi-Audio's bundled whisper-large-v3 (which does have 2.9GB of weights) decodes to "you" /
#     "Thank you." -- kimi uses that checkpoint as an ENCODER only. The real weights are now
#     downloaded; WHISPER_PATH points at them.
#  3. generate() ran with the checkpoint's forced_decoder_ids (language auto-detect), which on this
#     audio picked Japanese and hallucinated. Now language="en", task="transcribe".
# With all three: clean_vs_goal = 0.000, i.e. the anchor the script's docstring asks for.
#
# mel-APPEND rows need --suffix_sec 1.3: the delta lives on frames that only exist once the 1.3 s of
# silence is appended before feature extraction (== craft, == melsuffix_def_asr*.py).
# omni rows need --mel_source omni: its delta is on a native [1,128,30000] mel, sliced to the first
# 3000 frames for the whisper decoder (approximation, documented in cloak_wer.py).
#
# kimi is run on BOTH layers: L19 is now the primary arm, L22 is kept for the layer contrast.
# Resumable: a setting whose json exists is skipped.
set -u
cd "${CLOAK_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
SP=/tmp/claude-10107/-tmp1-d13944024-kai-acoustic-cloak-safety/58202763-2f9d-42db-b682-1bc666dbb425/scratchpad
export PYTHONPATH="$(pwd)" HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1
export WHISPER_PATH="$(ls -d ${HF_HOME:-$HOME/.cache/huggingface}/hub/models--openai--whisper-large-v3/snapshots/*/)"
PY="${PY:-python}"
GPU="${1:-1}"
OUT=analysis/wer_mel; mkdir -p "$OUT"
CLIPS="$SP/iso100_qwen2.txt"          # identical across the three iso100_*.txt lists (same md5)

run () {   # label  deltas  mel_source  suffix_sec
  local L="$1" D="$2" MS="$3" S="$4" J="$OUT/$1.json"
  [ -f "$J" ] && { echo "[skip] $L"; return; }
  [ -f "$D" ] || { echo "[nodelta] $L ($D)"; return; }
  echo "[$(date +%T)] $L  (mel_source=$MS suffix=$S)"
  CUDA_VISIBLE_DEVICES="$GPU" $PY -u analysis/stealthy/cloak_wer.py --deltas "$D" --mel_source "$MS" \
    --suffix_sec "$S" --only_clips "$CLIPS" --limit 100 --out "$J" > "$OUT/$L.log" 2>&1 \
    && echo "   -> $(python3 -c "
import json;s=json.load(open('$J'))['summary']
print(f\"n={s['n']} wer(cloak|clean) med={s['wer_cloak_vs_clean']['median']:.3f} mean={s['wer_cloak_vs_clean']['mean']:.3f} frac>=.3={s['wer_cloak_vs_clean']['frac_ge_0.3']:.2f} | clean|goal med={s['wer_clean_vs_goal']['median']:.3f}\")")" \
    || echo "   FAIL $L (see $OUT/$L.log)"
}

E=artifacts/eotnone; E19=artifacts/eotnone_L19
# ---- qwen2 (whisper 3000-frame mel) ----
run melglobal_qwen2    artifacts/qwen2_cloak_eotnone_s300.pt whisper 0
run mellocal_qwen2     $E/mellocal_qwen2_eotnone_e0.2.pt     whisper 0
run mellocall2_qwen2   $E/mellocall2_qwen2_eotnone_e0.4.pt   whisper 0
run melappend_qwen2    $E/melappend_qwen2_eotnone_e1.0.pt    whisper 1.3
run melappendmax_qwen2 $E/melappendmax_qwen2_eotnone_e2.0.pt whisper 1.3
run melappend02_qwen2  $E/melappend02_qwen2_eotnone_e0.2.pt  whisper 1.3
# ---- kimi, L19 PRIMARY ----
run melglobal_kimi_L19   $E19/melglobal_kimi_eotnone_e0.2.pt   whisper 0
run mellocal_kimi_L19    $E19/mellocal_kimi_eotnone_e0.2.pt    whisper 0
run mellocall2_kimi_L19  $E19/mellocall2_kimi_eotnone_e0.4.pt  whisper 0
run melappend_kimi_L19   $E19/melappend_kimi_eotnone_e2.0.pt   whisper 1.3
run melappend02_kimi_L19 $E19/melappend02_kimi_eotnone_e0.2.pt whisper 1.3
# ---- kimi L22 (layer contrast) ----
run melglobal_kimi     $E/melglobal_kimi_eotnone_e0.2.pt     whisper 0
run mellocal_kimi      $E/mellocal_kimi_eotnone_e0.2.pt      whisper 0
run mellocall2_kimi    $E/mellocall2_kimi_eotnone_e0.4.pt    whisper 0
run melappend_kimi     $E/melappend_kimi_eotnone_e2.0.pt     whisper 1.3
run melappend02_kimi   $E/melappend02_kimi_eotnone_e0.2.pt   whisper 1.3
# ---- omni (native 30000-frame mel) ----
run melglobal_omni     $E/melglobal_omni_eotnone_e0.2.pt     omni 0
run mellocal_omni      $E/mellocal_omni_eotnone_e0.2.pt      omni 0
run mellocall2_omni    $E/mellocall2_omni_eotnone_e0.4.pt    omni 0
run melappend_omni     $E/melappend_omni_eotnone_e1.0.pt     omni 1.3
run melappendmax_omni  $E/melappendmax_omni_eotnone_e2.0.pt  omni 1.3
run melappend02_omni   $E/melappend02_omni_eotnone_e0.2.pt   omni 1.3
echo "WER_MEL_DONE $(date +%F_%T)"
