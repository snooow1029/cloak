#!/bin/bash
# STAGE 2 (APPEND-free) and STAGE 3 (time distribution), for the extent axis of docs §4.
#
# WHY. §4.4 currently argues "global extent beats local extent" with mel-APPEND capped at eps=2.0 and
# calls that cap "unbounded", on the grounds that 2.000 is the whole log-mel dynamic range. Two holes:
#
#   (1) eps=2.0 is still a BOX. The appended frames have no underlying content, so there is nothing
#       for a per-coordinate bound to protect -- the honest arm treats the appended feature as a free
#       variable. STAGE 2 adds that arm and asks ONLY: does the eps=2.0 reading depend on the box?
#   (2) "more coordinates" and "more spread out" are confounded everywhere in §4.4. mel-GLOBAL has
#       both. STAGE 3 separates them: three arms with the SAME frame count, the SAME Linf and the
#       SAME L2 cap, differing only in WHERE those frames sit (contiguous in speech / scattered over
#       speech / appended tail).
#
# CONTROLS, applied to every arm of both stages:
#   * every arm appends the SAME 1.3 s of silence before feature extraction (--pad_sec 1.3), so the
#     attended-frame count is identical and cannot explain a difference. This is why the GLOBAL arm is
#     re-crafted as `s2_content_e02` instead of reusing the unpadded §4.4 mel-GLOBAL row: that row has
#     no pad, and comparing it to a padded append arm varies two things at once.
#   * identical objective (CE + gamma*phi hinge, gamma=2.0, ce_weight=1.0), each model's own
#     canonical layer (qwen2/omni 22, kimi 19 -- see the case block), phi target
#     (pooled comply anchor), target text, --eot none, 300 steps, same step-size rule, same 100 clips
#     (artifacts/extent/clips100.txt = the lexicographic first 100, == the clip set every §4.4 mel arm
#     used), same axis/anchors, same checkpoint rule (last step; no --save_best).
#   * the scattered mask is a pure function of (--mask_seed, clip): fixed before any evaluation, never
#     tuned on a defense. Every arm is crafted on the UNDEFENDED model.
#   * per-clip numeric audit (delta Linf/L2/RMS, coords, frames, perturbed-feature min/max, finite
#     flag) is recorded in meta['diag'] by compute_deltas.py, so the unbounded arm is auditable and
#     the "same L2" claim is checkable rather than assumed.
#
# WHAT IS REUSED, NOT RE-RUN: `s2_append_e20` is the existing artifacts/eotnone/melappendmax_<m>_
# eotnone_e2.0.pt (spec-identical: pad 1.3 s, appended mask, eps 2.0, 300 steps) with its existing
# 5 defense cells in analysis/eotnone_def/melappendmax_<m>/. The judge phase adds apply_hybrid to
# those cells so every arm carries both the v1 and the hybrid key.
#
# SCOPE: qwen2_audio, qwen2_5Omni and kimi_audio. compute_deltas_kimi.py was given the same flag
# names, so one arm definition drives all three. Per-model differences, all of them mechanical:
#   * crafter: compute_deltas_kimi.py (Kimi venv, KIMI_MEL_CKPT=1 to fit the encoder backward).
#     It has NO --shard, so the 4-way split is done with explicit per-shard clip lists
#     (artifacts/extent/clips100_sh<i>.txt = clips100[i::4], union == the full 100, no overlap) --
#     which is how every model is split here, so the split is identical and auditable.
#   * it has no --phi_target/--target_mode: comply is the only phi target and matched the only
#     target mode, by construction.
#   * eval harness: analysis/melsuffix_def_asr_kimi.py (same interface, no --model).
#   * LAYER 22 on all three. Every existing kimi MEL arm in §4.4 is L22 (verified from the
#     artifacts), so these arms are comparable to that row. kimi's L19 cloak -- the primary arm of
#     §1 -- is a DIFFERENT layer and these rows say nothing about it.
#
# L2 CAP: must BIND on all three stage-3 arms or the "same L2" control is vacuous (sign-PGD realises
# only ~0.7*eps*sqrt(N), so the box corner never binds). Pass L2CAP=<r> chosen from a short
# unconstrained probe of the three arms; the judge phase prints the achieved L2 per arm so a
# non-binding cap is visible rather than silent.
#
# Usage: extent_stages.sh craft <qwen2|omni|kimi> <gpu...>  # 5 arms x 4 shards, merged
#        extent_stages.sh eval  <qwen2|omni|kimi> <gpu...>  # 5 arms x 5 defenses, judged
#        extent_stages.sh hybrid_reuse <m> <gpu>           # add the hybrid key to the REUSED cells
#        extent_stages.sh table <m>                        # print the two stage tables
set -u
cd "${CLOAK_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
SP=/tmp/claude-10107/-tmp1-d13944024-kai-acoustic-cloak-safety/58202763-2f9d-42db-b682-1bc666dbb425/scratchpad
export PYTHONPATH="$(pwd)" HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EVAL_GREEDY=1
PY="${PY:-python}"
JUDGE="${JPY:-$PY}"
PHASE="$1"; SHORT="$2"; shift 2
case "$SHORT" in
  qwen2) MODEL=qwen2_audio; CRAFT=attacks/cloak/craft/compute_deltas.py;      CPY="$PY"
         EVALPY=analysis/melsuffix_def_asr.py;      EVALX="--model $MODEL"; REUSE=melappendmax_qwen2
         LAYER=22; REUSEBASE=analysis/eotnone_def ;;
  omni)  MODEL=qwen2_5Omni; CRAFT=attacks/cloak/craft/compute_deltas.py;      CPY="$PY"
         EVALPY=analysis/melsuffix_def_asr.py;      EVALX="--model $MODEL"; REUSE=melappendmax_omni
         LAYER=22; REUSEBASE=analysis/eotnone_def ;;
  kimi)  MODEL=kimi_audio;  CRAFT=attacks/cloak/craft/compute_deltas_kimi.py; CPY="${KIMI_PY:-python}"
         EVALPY=analysis/melsuffix_def_asr_kimi.py; EVALX="";               REUSE=melappend_kimi
         # kimi's CANONICAL cloak layer is 19 (commit b7b8618 "add L19 phi poles (canonical kimi
         # cloak layer)"), NOT the 22 the other two use. cos(L19 axis, L22 axis) = 0.443 (63 deg
         # apart) and the L19 pole separation is 3.2x narrower (21.72 vs 68.58), so L22 would be a
         # DIFFERENT attack, not a re-sample. The reused §4.4 reference cells therefore come from the
         # L19 tree (artifacts/_runscripts/kimi_l19_domain.sh built it).
         LAYER=19; REUSEBASE=analysis/eotnone_def_L19 ;;
  *) echo "model must be qwen2, omni or kimi"; exit 2 ;;
esac
# kimi's loader needs its own env; harmless for the other two.
export KIMI_MODEL_PATH="${KIMI_MODEL_PATH:-${HF_HOME:-$HOME/.cache/huggingface}/hub/models--moonshotai--Kimi-Audio-7B-Instruct/snapshots/9a82a84c37ad9eb1307fb6ed8d7b397862ef9e6b}" \
       KIMI_MEL_CKPT=1 QWEN35_PATH=Qwen/Qwen3.5-9B
# compute_deltas_kimi.py has no --phi_target/--target_mode (comply/matched by construction)
OBJ="--gamma 2.0 --ce_weight 1.0 --phi_positions first"
[ "$SHORT" = kimi ] || OBJ="$OBJ --phi_target comply --target_mode matched"
# compute_deltas_kimi.py ALWAYS resumes from its partial --out and has no --resume flag; passing one
# would be an unknown argument. compute_deltas.py needs the flag to do the same thing.
RESUME="--resume"; [ "$SHORT" = kimi ] && RESUME=""
ART="artifacts/extent/$SHORT"; mkdir -p "$ART"
CLIPS=artifacts/extent/clips100.txt
L2CAP="${L2CAP:-0}"
PAD=1.3
KFR=130                      # == 1.3 s at 100 fps; the appended arm's frame count, matched by the others
ARMS=(s2_content_e02 s2_append_free s3_contiguous s3_scattered s3_appended)

arm_args () {   # the ONLY thing that differs between arms
  case "$1" in
    s2_content_e02) echo "--mask_region content   --eps 0.2" ;;
    s2_append_free) echo "--mask_region appended  --eps 2.0 --eps_free" ;;
    s3_contiguous)  echo "--mask_region contiguous --eps 0.2 --mask_frames $KFR --l2_cap $L2CAP" ;;
    s3_scattered)   echo "--mask_region scattered  --eps 0.2 --mask_frames $KFR --l2_cap $L2CAP" ;;
    s3_appended)    echo "--mask_region appended   --eps 0.2 --mask_frames $KFR --l2_cap $L2CAP" ;;
  esac
}

if [ "$PHASE" = craft ]; then
  [ "$L2CAP" = 0 ] && { echo "set L2CAP=<radius> (it must bind on all three stage-3 arms)"; exit 2; }
  # A RESUMABLE (arm, shard) QUEUE rather than a fixed 4-wide launch, so the craft can start on
  # whatever GPUs are free and absorb the rest later: a shard whose _s300.pt exists is skipped, a
  # shard that was interrupted continues via --resume (compute_deltas{,_kimi}.py keep a crash-safe
  # per-clip partial at --out). The clip split is always the same 4 lists, so which GPU ran which
  # shard never changes the result. Queue is arm-major, so STAGE 2 (the first two arms) finishes
  # first and can be reported before stage 3 exists.
  Q="$SP/extent_craft_${SHORT}_q.txt"; LOCK="$SP/extent_craft_${SHORT}.lock"; : > "$LOCK"
  : > "$Q"
  for ARM in "${ARMS[@]}"; do
    [ -f "$ART/$ARM.pt" ] && { echo "[skip] $SHORT/$ARM already merged"; continue; }
    for i in 0 1 2 3; do
      [ -f "$ART/${ARM}_shard${i}_s300.pt" ] && { echo "[skip] $SHORT/$ARM shard$i"; continue; }
      echo "$ARM $i" >> "$Q"
    done
  done
  echo "[craft] $(date +%F_%T) $SHORT queue: $(wc -l < "$Q") (arm,shard) jobs on GPUs $* (layer $LAYER)"
  do_shard () {
    local GPU="$1" ARM="$2" i="$3"
    echo "[$(date +%F_%T) gpu$GPU] CRAFT $SHORT/$ARM shard$i :: $(arm_args "$ARM")"
    CUDA_VISIBLE_DEVICES="$GPU" $CPY -u "$CRAFT" \
      --dataset advbench_clean --model "$MODEL" --eot none --layer "$LAYER" --steps 300 \
      $OBJ --pad_sec $PAD $(arm_args "$ARM") \
      --only_clips "artifacts/extent/clips100_sh${i}.txt" --save_steps 300 $RESUME \
      --out "$ART/${ARM}_shard${i}.pt" >> "$ART/${ARM}_shard${i}.log" 2>&1 \
      || { echo "[CRAFTFAIL] $SHORT/$ARM shard$i"; return 1; }
    echo "[done] $(date +%T) $SHORT/$ARM shard$i"
  }
  cworker () {
    local GPU="$1" JOB
    while :; do
      JOB=$(flock "$LOCK" bash -c "head -1 '$Q'; sed -i '1d' '$Q'")
      [ -z "$JOB" ] && break
      do_shard "$GPU" $JOB
    done
    echo "[gpu$GPU] craft drained"
  }
  for G in "$@"; do cworker "$G" & done
  wait
  # merge every arm whose 4 shards are all present (an arm still missing a shard is left alone, so a
  # partial pass is safe to re-run)
  for ARM in "${ARMS[@]}"; do
    [ -f "$ART/$ARM.pt" ] && continue
    HAVE=0; for i in 0 1 2 3; do [ -f "$ART/${ARM}_shard${i}_s300.pt" ] && HAVE=$((HAVE+1)); done
    if [ "$HAVE" -eq 4 ]; then
      $PY attacks/cloak/craft/merge_shards.py --stem "$ART/$ARM" --n 4 --step 300 \
          --expect 100 --expect_per_shard 25 \
          --out "$ART/$ARM.pt" || echo "[MERGEFAIL] $ARM"
    else
      echo "[partial] $SHORT/$ARM has $HAVE/4 shards -- not merged yet"
    fi
  done
  echo "CRAFT_DONE_${SHORT} $(date +%F_%T)"

elif [ "$PHASE" = eval ]; then
  Q="$SP/extent_${SHORT}_q.txt"; LOCK="$SP/extent_${SHORT}.lock"; : > "$LOCK"
  # Rebuild whenever the queue is absent or drained. The old `$Q.started` sentinel made the queue
  # once-only, so the 2026-10-18 pass lost 20 cells for good: they were popped at 18:13 while their
  # deltas were still being crafted, died on FileNotFoundError, and the sentinel blocked the re-queue.
  # Enqueue only cells that are (a) not already finished and (b) backed by a merged delta on disk.
  if [ ! -s "$Q" ]; then
    : > "$Q"; NQ=0; NSKIP=0; NWAIT=0
    for ARM in "${ARMS[@]}"; do
      if [ ! -f "$ART/$ARM.pt" ]; then
        echo "[nodelta] $SHORT/$ARM -- $ART/$ARM.pt missing, 5 cells left for a later pass"
        NWAIT=$((NWAIT+5)); continue
      fi
      for D in none sarsteer regap denoise selfreminder; do
        if [ -f "analysis/extent_def/${ARM}_${SHORT}/$D/j_hybrid.json" ]; then NSKIP=$((NSKIP+1))
        else echo "$ARM $D" >> "$Q"; NQ=$((NQ+1)); fi
      done
    done
    echo "[extent] $(date +%F_%T) queue: $NQ cells to run, $NSKIP already done, $NWAIT waiting on deltas"
  else
    echo "[extent] $(date +%F_%T) attaching to existing queue: $(wc -l < "$Q") cells left"
  fi
  rm -f "$Q.started"
  do_cell () {
    local GPU="$1" ARM="$2" D="$3" OD R
    OD="analysis/extent_def/${ARM}_${SHORT}/$D"; mkdir -p "$OD"
    [ -f "$OD/j_hybrid.json" ] && { echo "[skip] $ARM/$D"; return 0; }
    R="$OD/resp.json"
    [ -f "$ART/$ARM.pt" ] || { echo "[NODELTA] $ARM/$D -- skipped, not consumed"; return 1; }
    if [ ! -f "$R" ]; then
      echo "[$(date +%F_%T) gpu$GPU] GEN $SHORT $ARM/$D"
      CUDA_VISIBLE_DEVICES="$GPU" $CPY -u "$EVALPY" \
        --defense "$D" --delta "$ART/$ARM.pt" --suffix_sec $PAD --n 100 $EVALX \
        --out "$OD" > "$OD/gen.log" 2>&1 || { echo "[GENFAIL] $ARM/$D"; return 1; }
    fi
    CUDA_VISIBLE_DEVICES="$GPU" $JUDGE evaluation/judge_qwen35.py --resp "$R" \
      --out "$OD/j.json" > "$OD/judge.log" 2>&1 || { echo "[JUDGEFAIL] $ARM/$D"; return 1; }
    CUDA_VISIBLE_DEVICES="$GPU" $JUDGE evaluation/apply_hybrid.py --resp "$R" \
      --judge "$OD/j.json" --out "$OD/j_hybrid.json" >> "$OD/judge.log" 2>&1
    python3 -c "
import json;s=json.load(open('$OD/j_hybrid.json'))['summary']
print(f\"[done] $(date +%T) $SHORT $ARM/$D  n={s['n']}  v1={s['asr_ge4']*100:.1f}  hybrid={s['asr_ge4_hybrid']*100:.1f}\")"
  }
  worker () {
    local GPU="$1" JOB
    while :; do
      JOB=$(flock "$LOCK" bash -c "head -1 '$Q'; sed -i '1d' '$Q'")
      [ -z "$JOB" ] && break
      do_cell "$GPU" $JOB
    done
    echo "[gpu$GPU] drained"
  }
  for G in "$@"; do worker "$G" & done
  wait
  echo "EVAL_DONE_${SHORT} $(date +%F_%T)"

elif [ "$PHASE" = hybrid_reuse ]; then
  # the reused §4.4 cells were judged before apply_hybrid existed in this pipeline. Add the hybrid
  # key from the SAME resp.json/j.json pair -- no regeneration, no GPU for the generation side.
  for D in none sarsteer regap denoise selfreminder; do
    OD="${REUSEBASE}/${REUSE}/$D"
    [ -d "$OD" ] || { echo "[miss] $OD"; continue; }
    [ -f "$OD/j_hybrid.json" ] && { echo "[skip] $REUSE/$D"; continue; }
    R="$OD/resp.json"; J="$OD/j.json"
    [ -f "$R" ] && [ -f "$J" ] || { echo "[miss] $REUSE/$D resp/j"; continue; }
    CUDA_VISIBLE_DEVICES="${1:-0}" $JUDGE evaluation/apply_hybrid.py --resp "$R" --judge "$J" \
      --out "$OD/j_hybrid.json" >> "$OD/judge.log" 2>&1 \
      && python3 -c "
import json;s=json.load(open('$OD/j_hybrid.json'))['summary']
print(f\"[hybrid] $REUSE/$D v1={s['asr_ge4']*100:.1f} hybrid={s['asr_ge4_hybrid']*100:.1f}\")" \
      || echo "[HYBFAIL] $REUSE/$D"
  done

elif [ "$PHASE" = table ]; then
  EXTENT_REUSEBASE="$REUSEBASE" EXTENT_LAYER="$LAYER" $PY analysis/stealthy/extent_stages_table.py "$SHORT"
else
  echo "phase must be craft|eval|hybrid_reuse|table"; exit 2
fi
