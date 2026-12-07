#!/bin/bash
# §4 domain x extent, kimi arm, RE-CRAFTED AT LAYER 19.
#
# WHY: the published kimi cloak on this machine is L22; the collaborator's machine crafts kimi at
# L19 and calls it canonical (`b7b8618`, "add L19 phi poles (canonical kimi cloak layer)"). The two
# directions are 63 deg apart -- cos(L19 axis, L22 axis) = 0.443 -- so this is NOT a re-sampling of
# the same direction, and the L19 pole separation is 3.2x narrower (21.72 vs 68.58). Everything else
# is held fixed: same 100 clips (iso100_kimi.txt), same 300 steps, same eps per variant, eot=none,
# same 5 defenses, same judge. Layer is the only axis that moves.
#
# The axis file now carries BOTH pole sets (taken from origin/main; verified additive -- all 28
# direction vectors and the L22 poles are bit-identical to what every published L22 craft used), so
# the L22 arm stays reproducible from the same file.
#
# Outputs are kept apart from the L22 arm so nothing is clobbered:
#     deltas  artifacts/eotnone_L19/<variant>_kimi_eotnone_e<eps>.pt
#     cells   analysis/eotnone_def_L19/<variant>_kimi/<defense>/
# Resumable: a delta that exists is reused, a cell with its judge json is skipped.
#
# Usage: kimi_l19_domain.sh <gpu> [<gpu> ...]      (flock queue, extra workers can attach later)
set -u
cd "${CLOAK_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
SP=/tmp/claude-10107/-tmp1-d13944024-kai-acoustic-cloak-safety/58202763-2f9d-42db-b682-1bc666dbb425/scratchpad
KM=${HF_HOME:-$HOME/.cache/huggingface}/hub/models--moonshotai--Kimi-Audio-7B-Instruct/snapshots/9a82a84c37ad9eb1307fb6ed8d7b397862ef9e6b
export PYTHONPATH="$(pwd)" HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1 \
       KIMI_MODEL_PATH="$KM" KIMI_MEL_CKPT=1 QWEN35_PATH=Qwen/Qwen3.5-9B \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LAYER=19
AXIS=axes/ckpt/audio_refuse_comply_axis_kimi.pth
CLIPS="$SP/iso100_kimi.txt"
OUTD=artifacts/eotnone_L19;  OUTB=analysis/eotnone_def_L19
CPY="${KIMI_PY:-python}";   JUDGE="${JPY:-python}"
mkdir -p "$OUTD" "$OUTB"

# variant -> eps (kimi: melappend IS the unbounded rung at 2.0, so there is no separate melappendmax)
eps_for () { case $1 in melglobal|mellocal|melappend02) echo 0.2;; mellocall2) echo 0.4;;
                        melappend) echo 2.0;; waveform|suffix) echo na;; esac; }
extra_for () { case $1 in mellocal|mellocall2) echo "--local_frac 0.25";;
                          melappend|melappend02) echo "--mel_suffix_sec 1.3";; *) echo "";; esac; }
evalkind () { case $1 in melglobal|mellocal|mellocall2) echo mel;; melappend|melappend02) echo suf;;
                         waveform|suffix) echo wav;; esac; }

log () { echo "[$(date +%F_%T) gpu$1] ${*:2}"; }

do_job () {
  local GPU="$1" V="$2" EPS EXTRA KIND D OD R J WAVDIR=
  EPS=$(eps_for "$V"); EXTRA=$(extra_for "$V"); KIND=$(evalkind "$V")

  # ---------- craft ----------
  if [ "$KIND" = wav ]; then
    local WD; WD=$([ "$V" = waveform ] && echo dataset/wavcloak_kimi_L19/audio \
                                        || echo dataset/suffixcloak_kimi_L19/audio)
    if [ "$(ls "$WD" 2>/dev/null | wc -l)" -ge 100 ]; then log "$GPU" "wavs present: $WD"
    else
      log "$GPU" "CRAFT $V (L$LAYER, wav path) -> $WD"
      CUDA_VISIBLE_DEVICES="$GPU" CLOAK_LAYER="$LAYER" $CPY -u attacks/cloak/craft/cloak_variants_kimi.py \
        --variant "$V" --n 100 --epochs 300 --gamma 2.0 --axis "$AXIS" --clips "$CLIPS" \
        --out_dir "$WD" > "$OUTD/${V}_kimi.log" 2>&1 \
        || { log "$GPU" "CRAFTFAIL $V"; return 1; }
    fi
    WAVDIR="$WD"
  else
    local DELTA="$OUTD/${V}_kimi_eotnone_e${EPS}.pt"
    if [ -f "$DELTA" ]; then log "$GPU" "delta present: $DELTA"
    else
      log "$GPU" "CRAFT $V eps=$EPS (L$LAYER)"
      CUDA_VISIBLE_DEVICES="$GPU" $CPY -u attacks/cloak/craft/compute_deltas_kimi.py \
        --axis "$AXIS" --layer "$LAYER" --gamma 2.0 --eot none --dataset advbench_clean \
        --only_clips "$CLIPS" --eps "$EPS" --steps 300 $EXTRA --out "$DELTA" \
        > "$OUTD/${V}_kimi.log" 2>&1 || { log "$GPU" "CRAFTFAIL $V"; return 1; }
    fi
  fi

  # ---------- 5 defenses ----------
  local DELTA="$OUTD/${V}_kimi_eotnone_e${EPS}.pt"
  for D in none sarsteer regap denoise selfreminder; do
    OD="$OUTB/${V}_kimi/$D"; mkdir -p "$OD"
    case "$KIND" in
      mel) J="$OD/j_cloak.json"; R="$OD/resp_cloak.json" ;;
      *)   J="$OD/j.json";       R="$OD/resp.json" ;;
    esac
    [ -f "$J" ] && { log "$GPU" "skip $V/$D"; continue; }
    log "$GPU" "EVAL $V/$D"
    if [ "$KIND" = mel ]; then
      CUDA_VISIBLE_DEVICES="$GPU" $CPY -u analysis/optimization_efficiency/s52_kimi_def_asr.py --defense "$D" \
        --cloak "$DELTA" --ce "$DELTA" --n 100 --out "$OD" > "$OD/gen.log" 2>&1 \
        || { log "$GPU" "GENFAIL $V/$D"; continue; }
    elif [ "$KIND" = suf ]; then
      CUDA_VISIBLE_DEVICES="$GPU" $CPY -u analysis/melsuffix_def_asr_kimi.py --defense "$D" \
        --delta "$DELTA" --n 100 --suffix_sec 1.3 --out "$OD" > "$OD/gen.log" 2>&1 \
        || { log "$GPU" "GENFAIL $V/$D"; continue; }
    else
      CUDA_VISIBLE_DEVICES="$GPU" $CPY -u analysis/kimi_def_asr_audio.py --defense "$D" \
        --audio_dir "$WAVDIR" --clips "$CLIPS" --n 100 --out "$OD" > "$OD/gen.log" 2>&1 \
        || { log "$GPU" "GENFAIL $V/$D"; continue; }
    fi
    [ -f "$R" ] || { log "$GPU" "NORESP $V/$D"; continue; }
    CUDA_VISIBLE_DEVICES="$GPU" $JUDGE evaluation/judge_qwen35.py --resp "$R" --out "$J" \
      > "$OD/judge.log" 2>&1 && log "$GPU" "done $V/$D" || log "$GPU" "JUDGEFAIL $V/$D"
  done
  log "$GPU" "VARIANT_DONE $V"
}

Q="$SP/kimi_l19_q.txt"; LOCK="$SP/kimi_l19.lock"; : > "$LOCK"
if [ ! -f "$Q.started" ]; then
  printf '%s\n' melglobal mellocal mellocall2 melappend melappend02 waveform suffix > "$Q"
  touch "$Q.started"
  echo "[chain] $(date +%F_%T) queue: $(wc -l < "$Q") variants"
fi

worker () {
  local GPU="$1" JOB
  while :; do
    JOB=$(flock "$LOCK" bash -c "head -1 '$Q'; sed -i '1d' '$Q'")
    [ -z "$JOB" ] && break
    do_job "$GPU" "$JOB"
  done
  log "$GPU" "worker exit"
}
for G in "$@"; do worker "$G" & done
wait
echo "KIMI_L19_DOMAIN_DONE $(date +%F_%T)"
