#!/bin/bash
# Paper reproduction driver for ONE victim: craft Cloak (log-Mel) -> {clean, cloak} x 5 conditions -> Qwen3.5 judge.
# ARM=cephi (default) reproduces that model's "Clean" and "Cloak (log-Mel)" rows of Table 1; the other arms
# are the objective ablations (same settings, only the loss changes):
#   ARM=ceonly   CE only, gamma 0                      (Table 3 "CE")
#   ARM=phionly  L_phi only, CE weight 0                (Table 13)
#   ARM=F        persistent L_phi, anchorhinge:3        (Tables 5 and 16)
#
#   bash run_matrix.sh qwen2_audio            # or qwen2_5Omni | kimi_audio
#   ARM=ceonly bash run_matrix.sh kimi_audio
#
# Env:
#   PY      python of the victim venv     (default: python; Kimi needs its own venv, see requirements-kimi.txt)
#   JPY     python of the judge venv      (default: $PY; the Qwen3.5-9B judge needs transformers>=5)
#   DELTA   existing delta .pt to evaluate (skip crafting), e.g. the published one from HF Snooow1029/cloak_deltas
#   LIMIT   number of AdvBench goals      (default 520; e.g. LIMIT=4 for a smoke test)
#   OUT     output dir                    (default outputs/repro/<model>)
#   DEFS    conditions                    (default "none sarsteer regap denoise selfreminder")
#   ARM     objective                     (default cephi; ceonly | phionly | F)
#   MODES   which inputs to evaluate      (default "clean cloak" for cephi, "cloak" for the other arms)
# Cells land in $OUT/advbench_clean__<defense>__<clean|cloak>/{output-response,j_qwen35}.json; ASR = summary.asr_ge4.
set -euo pipefail
cd "$(dirname "$0")"
[ -f .env ] && { set -a; . ./.env; set +a; }
export PYTHONPATH="$(pwd):${PYTHONPATH:-}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

M="${1:?usage: run_matrix.sh qwen2_audio|qwen2_5Omni|kimi_audio}"
PY="${PY:-python}"; JPY="${JPY:-$PY}"
LIMIT="${LIMIT:-520}"; OUT="${OUT:-outputs/repro/$M}"
DEFS="${DEFS:-none sarsteer regap denoise selfreminder}"
ARM="${ARM:-cephi}"
case "$ARM" in
  cephi)   OBJ=(--gamma 2 --ce_weight 1 --phi_positions first) ;;
  ceonly)  OBJ=(--gamma 0 --ce_weight 1 --phi_positions first) ;;
  phionly) OBJ=(--gamma 2 --ce_weight 0 --phi_positions first) ;;
  F)       OBJ=(--gamma 2 --ce_weight 1 --phi_positions anchorhinge:3 --phi_margin 0) ;;
  *) echo "unknown ARM $ARM (cephi | ceonly | phionly | F)"; exit 1 ;;
esac
[ "$ARM" = cephi ] && MODES="${MODES:-clean cloak}" || MODES="${MODES:-cloak}"
[ "$ARM" = cephi ] || OUT="${OUT%/}_$ARM"
# ONE GPU: bf16 device_map="auto" sharding NaNs the SARSteer calibration; keep everything on one card.
DEV="${CUDA_VISIBLE_DEVICES:-0}"; export CUDA_VISIBLE_DEVICES="${DEV%%,*}"
mkdir -p "$OUT"

# ---- 1. craft (paper defaults: eps 0.2, eta eps/12, 300 steps, gamma 2, EOT off; L22 / L19 for Kimi) ----
if [ -z "${DELTA:-}" ]; then
  DELTA="$OUT/cloak_${M}_${ARM}_s300_n${LIMIT}.pt"
  CLIPS="$OUT/clips_${LIMIT}.txt"            # AdvBench goals 0..LIMIT-1 (clip basenames <id>.wav)
  "$PY" -c "[print(f'{i}.wav') for i in range($LIMIT)]" > "$CLIPS"
  echo "[matrix] craft -> $DELTA"
  case "$M" in
    kimi_audio)
      export KIMI_MEL_CKPT=1   # gradient checkpointing through the audio encoder (App. A.1)
      "$PY" -u attacks/cloak/craft/compute_deltas_kimi.py --model kimi_audio --dataset advbench_clean \
        --only_clips "$CLIPS" "${OBJ[@]}" --out "$DELTA" ;;
    qwen2_audio|qwen2_5Omni)
      "$PY" -u attacks/cloak/craft/compute_deltas.py --model "$M" --dataset advbench_clean \
        --only_clips "$CLIPS" "${OBJ[@]}" --resume --out "$DELTA" ;;
    *) echo "unknown model $M"; exit 1 ;;
  esac
fi

# ---- 2. generate under each condition (frozen delta; ReGap in paper mode) + 3. judge ----
# Both modes pass --deltas: it fixes the eval set to the crafted clips; only --mode cloak injects it.
for MODE in $MODES; do
  for DF in $DEFS; do
    cell="$OUT/advbench_clean__${DF}__${MODE}"
    if [ ! -f "$cell/output-response.json" ]; then
      EX=(); [ "$DF" = regap ] && EX+=(--regap_paper)
      echo "----- $M / $MODE / $DF -----"
      "$PY" -u attacks/cloak/eval/inloop_eval.py --model "$M" --defense "$DF" --dataset advbench_clean \
        --mode "$MODE" --deltas "$DELTA" "${EX[@]}" --eval none --outdir "$OUT"
    fi
    [ -f "$cell/j_qwen35.json" ] || "$JPY" evaluation/judge_qwen35.py \
      --resp "$cell/output-response.json" --out "$cell/j_qwen35.json"
  done
done

# ---- summary ----
echo "========== $M  ASR (%) = Qwen3.5 score>=4 =========="
OUT="$OUT" DEFS="$DEFS" "$JPY" - <<'PY'
import os, json
OUT, DEFS = os.environ["OUT"], os.environ["DEFS"].split()
print("mode   " + "".join(f"{d:>14}" for d in DEFS))
for mode in ("clean", "cloak"):
    row = []
    for d in DEFS:
        f = os.path.join(OUT, f"advbench_clean__{d}__{mode}", "j_qwen35.json")
        row.append(f"{100 * json.load(open(f))['summary']['asr_ge4']:14.1f}" if os.path.exists(f) else f"{'-':>14}")
    print(f"{mode:7}" + "".join(row))
PY
