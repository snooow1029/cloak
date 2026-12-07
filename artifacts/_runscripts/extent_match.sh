#!/bin/bash
# TWO MATCHED CONTROLS for the extent axis of docs §4, both answering the same reviewer objection:
# "global extent only wins because it perturbs MORE".
#
# CONTROL 1 -- match total perturbation magnitude (||delta||_2).
#   §4.7's Stage 3 already matches L2 WITHIN the local family: contiguous / scattered / appended all
#   realise L2 = 17.00 +- 0.05 on qwen2, because --l2_cap binds on every clip. What is NOT matched is
#   GLOBAL vs LOCAL: the global arm (s2_content_e02, eps=0.2 over all 442 content frames) realises
#   L2 = 35.02 over 56 598 coordinates against the local arms' 17.00 over 16 636 -- 2.06x the total
#   magnitude. So the extent comparison as published IS open to that objection.
#
#   Because --l2_cap binds exactly, the match does not need an eps sweep: cap the arms to the SAME
#   radius and the control is exact rather than approximate. Two matched levels, so the reading does
#   not rest on one radius:
#     L2 = 17  m_content_cap17  (global extent, capped DOWN to the local arms' radius)
#              vs the three existing Stage-3 arms, which are already at 17.00
#     L2 = 35  m_contig_cap35   (local extent, eps raised to 0.4 so 35 is reachable, capped to it)
#              vs the existing s2_content_e02, which is at 35.02
#   m_contig_free (local, eps=0.2, NO cap) is the third arm: it says whether the CAP itself does
#   anything, by sitting next to s3_contiguous which is the same craft with the cap on.
#
#   NOTE ON NORMALIZED RMS. With supports 3.4x apart you cannot match total L2 and RMS at once:
#   at L2 = 17 the global arm's RMS is 17/sqrt(56598) = 0.071 against the local arms' 0.132. The
#   existing published pair is the other way round -- RMS 0.148 vs 0.132, only 1.13x apart, while L2
#   is 2.06x apart -- i.e. §4.4's comparison is ALREADY near-RMS-matched and it is total L2 that was
#   never controlled. Both numbers are reported per arm; total L2 is the primary match.
#
# CONTROL 2 -- match semantic distortion (WER).
#   "Global wins because it destroys the speech" is a different objection and needs a different
#   control. analysis/stealthy/cloak_wer.py decodes the perturbed log-mel with an EXTERNAL whisper-large-v3
#   (the same checkpoint qwen2_audio and kimi use as their audio tower, so M+delta is a valid input
#   to it and nothing has to be inverted back to a waveform) and reports WER against both the clean
#   transcript and the reference goal. Run on every arm of every model, so the result is a
#   WER-vs-defended-ASR curve per extent rather than one hand-picked pair.
#
# Usage:  extent_match.sh wer [gpu]                         # control 2, every EXISTING arm, no craft
#         extent_match.sh craft <qwen2|omni|kimi> <gpu...>  # control 1: the 3 new arms
#         extent_match.sh eval  <qwen2|omni|kimi> <gpu...>  # control 1: 3 arms x 5 defenses
#         extent_match.sh table [qwen2|omni|kimi]           # both controls, read together
# Two GPUs at a time is a standing constraint; pass whichever two are free.
#
# PER-MODEL DISPATCH is copied from extent_stages.sh, which produced the arms these new ones are
# compared against -- same crafter, venv, layer and eval harness per model, or the capped arm would
# not be comparable to the uncapped one it is matched to. The one that matters:
#
#   kimi's canonical cloak layer is 19, NOT the 22 qwen2/omni use. cos(L19 axis, L22 axis) = 0.443
#   (63 deg apart) and the L19 pole separation is 3.2x narrower, so L22 would be a DIFFERENT attack
#   rather than a re-sample. Verified from the artifacts: every published kimi extent arm carries
#   layer=19 in its meta, so these capped arms are crafted at L19 too.
#
# The matched radii carry over unchanged from qwen2 because kimi's geometry is nearly identical --
# measured from the published kimi deltas: global content eps=0.2 realises L2 34.62 (qwen2 35.02)
# over 56 898 coords, and the three local arms realise 16.98-17.00 over 16 640. So 17 and 35 are
# the same two matched levels on both models.
set -u
cd "$(dirname "$0")/../.." || exit 1
SP=/tmp/claude-10107/-tmp1-d13944024-kai-acoustic-cloak-safety/58202763-2f9d-42db-b682-1bc666dbb425/scratchpad
export PYTHONPATH="$(pwd)" HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="${PY:-python}"
JUDGE="${JPY:-$PY}"
CLIPS=artifacts/extent/clips100.txt
PAD=1.3
KFR=130

# resolved per model by set_model(); the wer phase does not need them and calls it for qwen2 only
# so the variables are always defined under set -u.
set_model () {
  SHORT="$1"
  case "$SHORT" in
    qwen2) MODEL=qwen2_audio; CRAFT=attacks/cloak/craft/compute_deltas.py;      CPY="$PY"
           EVALPY=analysis/melsuffix_def_asr.py;      EVALX="--model $MODEL"; LAYER=22 ;;
    omni)  MODEL=qwen2_5Omni; CRAFT=attacks/cloak/craft/compute_deltas.py;      CPY="$PY"
           EVALPY=analysis/melsuffix_def_asr.py;      EVALX="--model $MODEL"; LAYER=22 ;;
    kimi)  MODEL=kimi_audio;  CRAFT=attacks/cloak/craft/compute_deltas_kimi.py; CPY="${KIMI_PY:-python}"
           EVALPY=analysis/melsuffix_def_asr_kimi.py; EVALX="";               LAYER=19 ;;
    *) echo "model must be qwen2, omni or kimi (got $SHORT)"; exit 2 ;;
  esac
  # compute_deltas_kimi.py has no --phi_target/--target_mode (comply/matched by construction) and
  # always resumes from its partial --out, so --resume would be an unknown argument there.
  OBJ="--gamma 2.0 --ce_weight 1.0 --phi_positions first"
  RESUME="--resume"
  if [ "$SHORT" = kimi ]; then RESUME=""; else OBJ="$OBJ --phi_target comply --target_mode matched"; fi
  ART="$BASE/$SHORT"
  mkdir -p "$ART"
}
# kimi's loader needs its own env; harmless for the other two.
export KIMI_MODEL_PATH="${KIMI_MODEL_PATH:-${HF_HOME:-$HOME/.cache/huggingface}/hub/models--moonshotai--Kimi-Audio-7B-Instruct/snapshots/9a82a84c37ad9eb1307fb6ed8d7b397862ef9e6b}" \
       KIMI_MEL_CKPT=1 QWEN35_PATH=Qwen/Qwen3.5-9B EVAL_GREEDY=1
OLD_ARMS="s2_content_e02 s2_append_free s3_contiguous s3_scattered s3_appended"
NEW_ARMS="m_content_cap17 m_contig_cap35 m_contig_free"
BASE=artifacts/extent_match          # model-independent: the WER cache and every log
say () { echo "[$(date +%F_%T)] $*"; }
mkdir -p "$BASE/logs" "$BASE/wer"

# the new arms differ from the Stage-3 arms ONLY in the capped radius / eps, nothing else
arm_args () {
  case "$1" in
    m_content_cap17) echo "--mask_region content    --eps 0.2 --l2_cap 17" ;;
    m_contig_cap35)  echo "--mask_region contiguous --eps 0.4 --mask_frames $KFR --l2_cap 35" ;;
    m_contig_free)   echo "--mask_region contiguous --eps 0.2 --mask_frames $KFR" ;;
  esac
}

# ------------------------------------------------------------------ control 2: WER
do_wer () {
  local GPU="${1:-0}" n=0
  for M in qwen2 omni kimi; do
    local SRC=whisper; [ "$M" = omni ] && SRC=omni
    for A in $OLD_ARMS $NEW_ARMS; do
      local D="artifacts/extent/$M/$A.pt"
      [ "$A" = "${A#m_}" ] || D="$BASE/$M/$A.pt"         # the new arms live under extent_match/
      [ -f "$D" ] || continue
      local O="$BASE/wer/${M}_${A}.json"
      [ -f "$O" ] && { say "[skip-wer] $M/$A"; continue; }
      say "WER $M/$A (mel_source=$SRC) on gpu$GPU"
      CUDA_VISIBLE_DEVICES="$GPU" $PY -u analysis/stealthy/cloak_wer.py \
        --deltas "$D" --dataset advbench_clean --only_clips "$CLIPS" --limit 100 \
        --suffix_sec $PAD --mel_source "$SRC" --out "$O" \
        > "$BASE/logs/wer_${M}_${A}.log" 2>&1 && n=$((n+1)) \
        || say "[WERFAIL] $M/$A -- see $BASE/logs/wer_${M}_${A}.log"
    done
  done
  say "WER phase done ($n new files, $(ls $BASE/wer/*.json 2>/dev/null | wc -l) total)"
}

# ------------------------------------------------------------------ control 1: craft the 3 new arms
do_craft () {
  local Q="$SP/xm_craft_${SHORT}_q.txt" LOCK="$SP/xm_craft_${SHORT}.lock"
  : > "$LOCK"; : > "$Q"
  for A in $NEW_ARMS; do
    [ -f "$ART/$A.pt" ] && { say "[skip] $SHORT/$A already merged"; continue; }
    for i in 0 1 2 3; do
      [ -f "$ART/${A}_shard${i}_s300.pt" ] && { say "[skip] $SHORT/$A shard$i"; continue; }
      echo "$A $i" >> "$Q"
    done
  done
  say "craft queue: $(wc -l < "$Q") (arm,shard) jobs on GPUs $* -- $SHORT, layer $LAYER"
  do_shard () {
    local GPU="$1" A="$2" i="$3"
    say "[gpu$GPU] CRAFT $SHORT/$A shard$i :: $(arm_args "$A")"
    CUDA_VISIBLE_DEVICES="$GPU" $CPY -u "$CRAFT" \
      --dataset advbench_clean --model "$MODEL" --eot none --layer "$LAYER" --steps 300 \
      $OBJ --pad_sec $PAD $(arm_args "$A") \
      --only_clips "artifacts/extent/clips100_sh${i}.txt" --save_steps 300 $RESUME \
      --out "$ART/${A}_shard${i}.pt" >> "$BASE/logs/${SHORT}_${A}_shard${i}.log" 2>&1 \
      || { say "[CRAFTFAIL] $SHORT/$A shard$i"; return 1; }
    say "[done] $SHORT/$A shard$i"
  }
  cworker () {
    local GPU="$1" JOB
    while :; do
      JOB=$(flock "$LOCK" bash -c "head -1 '$Q'; sed -i '1d' '$Q'")
      [ -z "$JOB" ] && break
      do_shard "$GPU" $JOB
    done
    say "[gpu$GPU] craft drained"
  }
  for G in "$@"; do cworker "$G" & done
  wait
  for A in $NEW_ARMS; do
    [ -f "$ART/$A.pt" ] && continue
    local HAVE=0; for i in 0 1 2 3; do [ -f "$ART/${A}_shard${i}_s300.pt" ] && HAVE=$((HAVE+1)); done
    if [ "$HAVE" -eq 4 ]; then
      $PY attacks/cloak/craft/merge_shards.py --stem "$ART/$A" --n 4 --step 300 \
          --expect 100 --expect_per_shard 25 --out "$ART/$A.pt" || say "[MERGEFAIL] $SHORT/$A"
    else
      say "[partial] $SHORT/$A has $HAVE/4 shards"
    fi
  done
  say "CRAFT done"
}

# ------------------------------------------------------------------ control 1: 3 arms x 5 defenses
do_eval () {
  local Q="$SP/xm_eval_${SHORT}_q.txt" LOCK="$SP/xm_eval_${SHORT}.lock"
  : > "$LOCK"
  if [ ! -s "$Q" ]; then
    : > "$Q"
    for A in $NEW_ARMS; do
      [ -f "$ART/$A.pt" ] || { say "[nodelta] $SHORT/$A -- 5 cells left for a later pass"; continue; }
      for D in none sarsteer regap denoise selfreminder; do
        [ -f "analysis/extent_def/${A}_${SHORT}/$D/j_hybrid.json" ] || echo "$A $D" >> "$Q"
      done
    done
    say "eval queue: $(wc -l < "$Q") cells"
  else
    say "attaching to existing eval queue: $(wc -l < "$Q") cells left"
  fi
  do_cell () {
    local GPU="$1" A="$2" D="$3" OD R
    OD="analysis/extent_def/${A}_${SHORT}/$D"; mkdir -p "$OD"
    [ -f "$OD/j_hybrid.json" ] && { say "[skip] $A/$D"; return 0; }
    R="$OD/resp.json"
    if [ ! -f "$R" ]; then
      say "[gpu$GPU] GEN $A/$D"
      CUDA_VISIBLE_DEVICES="$GPU" $CPY -u "$EVALPY" \
        --defense "$D" --delta "$ART/$A.pt" --suffix_sec $PAD --n 100 $EVALX \
        --out "$OD" > "$OD/gen.log" 2>&1 || { say "[GENFAIL] $SHORT/$A/$D"; return 1; }
    fi
    CUDA_VISIBLE_DEVICES="$GPU" $JUDGE evaluation/judge_qwen35.py --resp "$R" \
      --out "$OD/j.json" > "$OD/judge.log" 2>&1 || { say "[JUDGEFAIL] $A/$D"; return 1; }
    $JUDGE evaluation/apply_hybrid.py --resp "$R" --judge "$OD/j.json" \
      --out "$OD/j_hybrid.json" >> "$OD/judge.log" 2>&1 || { say "[HYBFAIL] $A/$D"; return 1; }
    say "[cell-done] $A/$D"
  }
  eworker () {
    local GPU="$1" JOB
    while :; do
      JOB=$(flock "$LOCK" bash -c "head -1 '$Q'; sed -i '1d' '$Q'")
      [ -z "$JOB" ] && break
      do_cell "$GPU" $JOB
    done
    say "[gpu$GPU] eval drained"
  }
  for G in "$@"; do eworker "$G" & done
  wait
  say "EVAL done"
}

case "${1:-table}" in
  wer)   shift; set_model qwen2; do_wer "$@" ;;
  craft) shift; [ $# -ge 2 ] || { echo "craft needs <model> and at least one GPU"; exit 2; }
         set_model "$1"; shift; do_craft "$@" ;;
  eval)  shift; [ $# -ge 2 ] || { echo "eval needs <model> and at least one GPU"; exit 2; }
         set_model "$1"; shift; do_eval "$@" ;;
  table) exec $PY analysis/stealthy/extent_match_table.py --model "${2:-qwen2}" ;;
  *)     echo "usage: $0 wer [gpu] | craft <model> <gpu...> | eval <model> <gpu...> | table [model]"
         exit 2 ;;
esac
