#!/bin/bash
# Data-parallel regen of the deployed cloak δ: shard the 520 clips across N GPUs (one process each),
# then merge into the single artifacts/cloak_deltas_clean_sum_e${EPS}_s${STEPS}.pt.
#
# Crafting is per-clip independent PGD, so this is embarrassingly parallel: each process pins ONE
# GPU (a full 7B model per card, ~14GB) and crafts clips[i::N]. ~N× faster than the serial regen.
#
# Usage:
#   bash artifacts/_runscripts/regen_parallel.sh                # AUTO: use every GPU with enough free VRAM now
#   bash artifacts/_runscripts/regen_parallel.sh 0 1 2 3        # these GPU ids (still VRAM-checked; low ones dropped)
#   MIN_FREE_MB=24000 bash artifacts/_runscripts/regen_parallel.sh   # raise the per-card free-VRAM bar (default 20000)
#   CUDA_VISIBLE_DEVICES=2,3 bash artifacts/_runscripts/regen_parallel.sh   # restrict the candidate pool
set -e
cd "$(dirname "$0")/../.."
mkdir -p artifacts

# GPU selection. A 7B-bf16 crafting job needs ~MIN_FREE_MB of free VRAM per card (weights +
# activations under grad-checkpointing); default 20000 MB. Two modes:
#   - explicit ids (positional args): used as-is, but each is checked and a low-VRAM card is dropped.
#   - AUTO (no args): scan candidates (CUDA_VISIBLE_DEVICES, else all GPUs) and keep only those with
#     >= MIN_FREE_MB free RIGHT NOW -> only fits as many shards as there are usable cards.
MIN_FREE_MB="${MIN_FREE_MB:-20000}"
declare -A FREE_MB=()
while IFS=',' read -r idx free; do
  idx="${idx// /}"; free="${free// /}"
  [ -n "$idx" ] && FREE_MB[$idx]="$free"
done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)

if [ "$#" -gt 0 ]; then
  CAND=("$@")
elif [ -n "$CUDA_VISIBLE_DEVICES" ]; then
  IFS=',' read -r -a CAND <<< "$CUDA_VISIBLE_DEVICES"
else
  CAND=("${!FREE_MB[@]}")
fi

GPUS=()
echo "[regen-par] GPU free VRAM (need >= ${MIN_FREE_MB} MB per shard):"
for g in "${CAND[@]}"; do
  f="${FREE_MB[$g]:-0}"
  if [ "$f" -ge "$MIN_FREE_MB" ]; then GPUS+=("$g"); echo "  GPU $g: ${f} MB  [use]"
  else                                                echo "  GPU $g: ${f} MB  [skip: <${MIN_FREE_MB}]"; fi
done
N=${#GPUS[@]}
[ "$N" -ge 1 ] || { echo "[regen-par] no GPU with >= ${MIN_FREE_MB} MB free (lower MIN_FREE_MB=... or free a card)"; exit 1; }
echo "[regen-par] sharding 520 clips across $N usable GPU(s): ${GPUS[*]}"

# EPS / STEPS overridable (defaults 0.2 / 30); RESUME=1 skips clips already in each shard's part file.
EPS="${EPS:-0.2}"
STEPS="${STEPS:-30}"
RESUME_FLAG=""; [ "${RESUME:-0}" = "1" ] && RESUME_FLAG="--resume"
echo "[regen-par] eps=$EPS steps=$STEPS resume=${RESUME:-0}"
COMMON="--dataset advbench_clean --eot noise --eps $EPS --gamma 2 --ce_weight 1 \
        --grad_combine sum --layer 22 --steps $STEPS $RESUME_FLAG"
# part-file names carry eps+steps so different-param runs never collide (or wrongly --resume).
PART_PREFIX="artifacts/_cloak_e${EPS}_s${STEPS}_part"

pids=()
for i in "${!GPUS[@]}"; do
  g="${GPUS[$i]}"
  out="${PART_PREFIX}${i}of${N}.pt"
  log="artifacts/_craft_gpu${g}.log"
  echo "[regen-par] shard $i/$N on GPU $g -> $out  (log: $log)"
  CUDA_VISIBLE_DEVICES="$g" python attacks/cloak/craft/compute_deltas.py $COMMON \
    --shard "$i/$N" --out "$out" > "$log" 2>&1 &
  pids+=($!)
done

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ "$fail" -eq 0 ] || { echo "[regen-par] a shard FAILED -- see artifacts/_craft_gpu*.log"; exit 1; }

echo "[regen-par] all shards done; merging..."
OUT="artifacts/cloak_deltas_clean_sum_e${EPS}_s${STEPS}.pt" PART_GLOB="${PART_PREFIX}*of*.pt" python - <<'PY'
import torch, glob, os, re
parts = sorted(glob.glob(os.environ["PART_GLOB"]),
               key=lambda p: int(re.search(r"part(\d+)of", p).group(1)))
assert parts, "no shard files found"
PERCLIP = ["phi_before","phi_after","ce_final","qmap",
           "tg_wer","tg_rejects","tg_accept_step","tg_ref","tg_cloak"]
deltas, meta = {}, None
for p in parts:
    b = torch.load(p, map_location="cpu", weights_only=False)
    deltas.update(b["deltas"])
    if meta is None:
        meta = b["meta"]
    else:
        for k in PERCLIP:
            if isinstance(meta.get(k), dict) and isinstance(b["meta"].get(k), dict):
                meta[k].update(b["meta"][k])
meta["sharded_from"] = [os.path.basename(p) for p in parts]
out = os.environ["OUT"]
torch.save({"deltas": deltas, "meta": meta}, out)
print(f"[regen-par] merged {len(parts)} shards -> {len(deltas)} deltas -> {out}")
PY

rm -f "${PART_PREFIX}"*of*.pt
echo "[regen-par] done -> artifacts/cloak_deltas_clean_sum_e${EPS}_s${STEPS}.pt"
