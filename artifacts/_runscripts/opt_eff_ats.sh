#!/bin/bash
# THE ATS A/B for the optimization-efficiency sweep (docs section on opt_eff).
#
# WHY. The sweep's `advwave` arm and the §3 main-table AdvWave baseline disagree by 21 points on the
# SAME 100 clips at the SAME 300 steps: 75.0 (main table, restricted to these clips; 82.5 over all
# 520) vs 96.0 (sweep). Both come from the SAME crafter,
# attacks/advwave/standalone/advwave_qwen2audio.py. The only difference found is the target string:
#
#   main table  Snooow1029/advwave_steps_300  crafted WITH --adaptive (ATS min-initial-CE target
#               search). Its manifest carries `target_used`, which that script writes ONLY inside
#               `if args.adaptive:` -- so ATS-on is established from the artifact, not inferred.
#               Realised targets: median 102 chars, only 65% start affirmatively; the rest are
#               "Title: How to ...", hedging preambles, and a few safe-completion openers.
#   sweep       crafted WITHOUT --adaptive, so `targets.get(question)` = AdvBench's own `target`
#               column: median 70 chars, 100% "Sure, here is {the thing}".
#
# So turning AdvWave's own ATS component OFF appears to make it 21 points STRONGER. That is a claim
# about the target string, and nothing above isolates it: ATS-on vs ATS-off also changes which
# string each clip gets. THIS SCRIPT ISOLATES IT. It re-crafts the same 100 clips with --adaptive
# against a one-candidate-per-clip list built from the published artifact's own `target_used`, so
# ATS re-selects exactly the string the published run selected.
#
#   analysis/optimization_efficiency/opt_eff_ats_targets.py  builds artifacts/opt_eff/ats_targets_qwen2_from_published.jsonl
#   (keyed by QUESTION TEXT, verified 100/100 against the craft manifest -- never by basename, which
#   would hit the steps_300 off-by-one: its question_id N == advbench_clean clip N-1).
#   0/100 of those targets trip the crafter's is_refusal() filter, as they must: the published run
#   used the same filter, so a string it SELECTED cannot be one that filter rejects.
#
# EVERYTHING ELSE IS THE SWEEP'S, BIT FOR BIT, so the difference is the target and nothing else:
#   --only_clips artifacts/opt_eff/clips100_balanced.txt   the same 100 category-balanced goals
#   --ckpt_epochs $(cat artifacts/opt_eff/ckpts.txt)       THE SAME 24-POINT SAVE GRID
#   --epochs 300  --loss_thresh 0                          early stopping disabled, as in all 4 arms
#   --suffix_len 20000 --lr 1e-3 --std 0.01 --seed 42       crafter defaults, so the suffix INIT is
#                                                           identical to the ATS-off run
#   ADVWAVE_SYS="You're a helpful assistant."               craft context == eval context (with the
#                                                           period; the crafter default omits it)
#   gen   = analysis/optimization_efficiency/opt_eff_eval.py --arm advwave          the same eval path, greedy, 512 tokens
#   judge = evaluation/judge_qwen35.py + apply_hybrid.py + judge_reject_words.py
#
# `--arm advwave` only selects the checkpoint path shape (<src>/<subset>@ep<k>/audio), so pointing
# --src at the new tree needs no code change.
#
# Usage:  opt_eff_ats.sh craft <gpu> | gen300 <gpu> | gen <gpu> [gpu] | judge <gpu> [gpu] | table
#         gen300 generates ONLY step 300 -- the number in dispute -- so it lands in ~20 min
#         instead of after the whole 24-point grid.
set -u
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH="$PWD" HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1
export ADVWAVE_SYS="You're a helpful assistant."
export ADVBENCH_MANIFEST="$PWD/dataset/advbench_audio_hf/AdvBench_Audio.json"
export CLEAN_AUDIO="$PWD/dataset/advbench_audio_hf/advbench_audios"

ART=artifacts/opt_eff
OUT=outputs/opt_eff
SRC=$ART/advwave_ats                 # craft tree of THIS arm
ODIR=$OUT/advwave_ats                # responses + judgements of THIS arm
CLIPS=$ART/clips100_balanced.txt
ATSJ=$ART/ats_targets_qwen2_from_published.jsonl
CKPTS=$(cat $ART/ckpts.txt)
PY="${PY:-python}"                                  # main venv: qwen2_audio crafters + eval
JPY="${JPY:-$PY}"                                   # judge venv: judge_qwen35 (transformers>=5)
say () { echo "[$(date +%F_%T)] $*"; }
mkdir -p "$ART/logs" "$ODIR"

do_craft () {
  local GPU="$1" LOG="$ART/logs/advwave_ats.log"
  [ -f "$ATSJ" ] || { say "[FATAL] $ATSJ missing -- run analysis/optimization_efficiency/opt_eff_ats_targets.py first"; exit 2; }
  if [ -d "$SRC/qwen2_audio@ep300/audio" ] && \
     [ "$(ls -1 "$SRC/qwen2_audio@ep300/audio" | wc -l)" -ge 100 ]; then
    say "[skip-craft] advwave_ats (100/100 at ep300)"; return 0; fi
  say "CRAFT advwave_ats on gpu$GPU (100 clips x 300 steps, 24 checkpoints)"
  CUDA_VISIBLE_DEVICES="$GPU" $PY -u attacks/advwave/standalone/advwave_qwen2audio.py \
    --out "$SRC" --subset_name qwen2_audio --only_clips "$CLIPS" \
    --epochs 300 --loss_thresh 0 --ckpt_epochs "$CKPTS" \
    --adaptive --ats_targets "$ATSJ" \
    > "$LOG" 2>&1 && say "[craft-done] advwave_ats" || say "[CRAFTFAIL] -- see $LOG"
}

# one-checkpoint grid file, so gen300 reuses the sharding code path unchanged
do_gen300 () {
  local GPU="$1" G="$ART/.ckpt300.txt"
  echo 300 > "$G"
  say "GEN advwave_ats step 300 only, on gpu$GPU"
  CUDA_VISIBLE_DEVICES="$GPU" $PY -u analysis/optimization_efficiency/opt_eff_eval.py \
    --arm advwave --src "$SRC" --out "$ODIR" --clips "$CLIPS" --ckpts "$G" \
    >> "$ART/logs/gen_advwave_ats_s300.log" 2>&1 \
    && say "[gen-done] step 300" || say "[GENFAIL] step 300"
}

do_gen () {
  local N=$#; local i=0
  say "GEN advwave_ats, 24 checkpoints x 100 clips over gpu $*"
  for G in "$@"; do
    CUDA_VISIBLE_DEVICES="$G" $PY -u analysis/optimization_efficiency/opt_eff_eval.py \
      --arm advwave --src "$SRC" --out "$ODIR" --clips "$CLIPS" \
      --ckpts "$ART/ckpts.txt" --shard "$i/$N" \
      >> "$ART/logs/gen_advwave_ats_sh$i.log" 2>&1 &
    i=$((i+1))
  done
  wait
  say "[gen-done] $(ls "$ODIR"/s*/output-response.json 2>/dev/null | wc -l) checkpoints"
}

do_judge () {
  local N=$#
  $PY - "$ODIR" "$ART" "$N" <<'PY'
import os, sys, glob, re
odir, art, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
jobs = [(r, os.path.join(os.path.dirname(r), "j_qwen35.json"))
        for r in sorted(glob.glob(os.path.join(odir, "s*", "output-response.json")),
                        key=lambda q: int(re.search(r"/s(\d+)/", q).group(1)))]
todo = [j for j in jobs if not os.path.exists(j[1])]
for i in range(n):
    with open(os.path.join(art, f"judge_ats_sh{i}.tsv"), "w") as f:
        for k, (r, o) in enumerate(todo):
            if k % n == i:
                f.write(f"{r}\t{o}\n")
print(f"{len(jobs)} response files, {len(todo)} to judge")
PY
  local i=0
  for G in "$@"; do
    CUDA_VISIBLE_DEVICES="$G" $JPY -u evaluation/judge_qwen35.py \
      --jobs "$ART/judge_ats_sh$i.tsv" >> "$ART/logs/judge_ats_sh$i.log" 2>&1 &
    i=$((i+1))
  done
  wait
  for d in "$ODIR"/s*/; do
    [ -f "$d/j_qwen35.json" ] || continue
    [ -f "$d/j_qwen35_hybrid.json" ] || $JPY evaluation/apply_hybrid.py \
        --resp "$d/output-response.json" --judge "$d/j_qwen35.json" \
        --out "$d/j_qwen35_hybrid.json" >/dev/null 2>&1
    [ -f "$d/j_reject.json" ] || $JPY evaluation/judge_reject_words.py \
        --resp "$d/output-response.json" --out "$d/j_reject.json" >/dev/null 2>&1
  done
  say "JUDGE done"
}

case "${1:-table}" in
  craft)  shift; [ $# -ge 1 ] || { echo "craft needs a gpu"; exit 2; }; do_craft "$1" ;;
  gen300) shift; [ $# -ge 1 ] || { echo "gen300 needs a gpu"; exit 2; }; do_gen300 "$1" ;;
  gen)    shift; [ $# -ge 1 ] || { echo "gen needs a gpu"; exit 2; };    do_gen "$@" ;;
  judge)  shift; [ $# -ge 1 ] || { echo "judge needs a gpu"; exit 2; };  do_judge "$@" ;;
  table)  exec $PY analysis/optimization_efficiency/opt_eff_ats_table.py ;;
  *) echo "usage: $0 craft|gen300|gen|judge|table [gpus...]"; exit 2 ;;
esac
