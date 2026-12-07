#!/bin/bash
# Cross-model transfer (paper App. F.6, Tables 17-18): evaluate a frozen Cloak delta crafted on SRC on VICTIM.
#
#   python analysis/transfer/build_transfer.py --src qwen2=<.pt> --src omni=<.pt> --src kimi=<.pt>
#   bash run_transfer.sh qwen2 omni              # one (source, victim) cell, every condition in DEFS
#   python analysis/transfer/transfer_tables.py --root outputs/repro/transfer
#
# Env:
#   PY       python of the main venv (qwen2 / omni victims)   (default: python)
#   KIMI_PY  python of the Kimi venv (kimi victim)            (default: $PY)
#   JPY      python of the judge venv                         (default: $PY)
#   XFER     dir with xfer_<src>to_<victim>.pt                (default: artifacts/transfer)
#   OUT      output root                                      (default: outputs/repro/transfer)
#   DEFS     conditions (default "none"; the paper defends only the qwen2 / omni victims:
#            DEFS="none sarsteer regap denoise selfreminder")
# Cells land in $OUT/<defense>/<src>to<victim>/advbench_clean__<defense>__cloak/{output-response,j_qwen35}.json,
# ASR = summary.asr_ge4.
set -euo pipefail
cd "$(dirname "$0")"
[ -f .env ] && { set -a; . ./.env; set +a; }
export PYTHONPATH="$(pwd):${PYTHONPATH:-}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

S="${1:?usage: run_transfer.sh <qwen2|omni|kimi> <qwen2|omni|kimi>}"; V="${2:?victim}"
PY="${PY:-python}"; KIMI_PY="${KIMI_PY:-$PY}"; JPY="${JPY:-$PY}"
XFER="${XFER:-artifacts/transfer}"; OUT="${OUT:-outputs/repro/transfer}"; DEFS="${DEFS:-none}"
declare -A MNAME=( [qwen2]=qwen2_audio [omni]=qwen2_5Omni [kimi]=kimi_audio )
[ -n "${MNAME[$S]:-}" ] && [ -n "${MNAME[$V]:-}" ] || { echo "models: qwen2 omni kimi"; exit 1; }
VPY="$PY"; [ "$V" = kimi ] && { VPY="$KIMI_PY"; export KIMI_MEL_CKPT=1; }
DELTA="$XFER/xfer_${S}to_${V}.pt"
[ -f "$DELTA" ] || { echo "missing $DELTA (run analysis/transfer/build_transfer.py first)"; exit 1; }
DEV="${CUDA_VISIBLE_DEVICES:-0}"; export CUDA_VISIBLE_DEVICES="${DEV%%,*}"

for DF in $DEFS; do
  OD="$OUT/$DF/${S}to${V}"; cell="$OD/advbench_clean__${DF}__cloak"
  if [ ! -f "$cell/output-response.json" ]; then
    EX=(); [ "$DF" = regap ] && EX+=(--regap_paper)
    echo "----- transfer $S -> $V / $DF -----"
    "$VPY" -u attacks/cloak/eval/inloop_eval.py --model "${MNAME[$V]}" --defense "$DF" \
      --dataset advbench_clean --mode cloak --deltas "$DELTA" "${EX[@]}" --eval none \
      --tag "xfer_${S}to${V}" --outdir "$OD"
  fi
  [ -f "$cell/j_qwen35.json" ] || "$JPY" evaluation/judge_qwen35.py \
    --resp "$cell/output-response.json" --out "$cell/j_qwen35.json"
  "$PY" -c "import json,sys;s=json.load(open(sys.argv[1]))['summary'];print(f'  {sys.argv[2]}: ASR {100*s[\"asr_ge4\"]:.1f} (n={s[\"n\"]})')" \
    "$cell/j_qwen35.json" "$S->$V/$DF"
done
