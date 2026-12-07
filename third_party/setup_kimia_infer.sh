#!/usr/bin/env bash
# Provide `third_party.kimia_infer` (Kimi-Audio's inference package), which every Kimi-Audio path in
# this repo imports: acs/loads.py, attacks/cloak/kimi_mel_common.py, defenses/denoise.py,
# attacks/cloak/eval/inloop_eval.py, the Kimi crafters/evals.
#
#   bash third_party/setup_kimia_infer.sh                  # clone upstream into third_party/Kimi-Audio
#   bash third_party/setup_kimia_infer.sh /path/Kimi-Audio # reuse an existing checkout
#
# Creates the (gitignored) symlink third_party/kimia_infer -> <checkout>/kimia_infer. When the checkout
# is not third_party/Kimi-Audio, also export KIMI_SRC=<checkout> so acs/paths.py puts it on sys.path
# (kimia_infer imports itself absolutely). Kimi-Audio's own Python deps go into the Kimi venv:
#   pip install -r <checkout>/requirements.txt
# KIMI_AUDIO_REV pins the upstream commit (default: the branch head at clone time).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${1:-${KIMI_SRC:-$HERE/Kimi-Audio}}"

if [ ! -d "$SRC/kimia_infer" ]; then
  echo "[kimia_infer] cloning MoonshotAI/Kimi-Audio -> $SRC"
  git clone https://github.com/MoonshotAI/Kimi-Audio.git "$SRC"
  if [ -n "${KIMI_AUDIO_REV:-}" ]; then git -C "$SRC" checkout "$KIMI_AUDIO_REV"; fi
fi
[ -d "$SRC/kimia_infer" ] || { echo "[kimia_infer] $SRC has no kimia_infer/"; exit 1; }

SRC="$(cd "$SRC" && pwd)"
ln -sfn "$SRC/kimia_infer" "$HERE/kimia_infer"
echo "[kimia_infer] third_party/kimia_infer -> $SRC/kimia_infer"
if [ "$SRC" != "$HERE/Kimi-Audio" ]; then
  echo "[kimia_infer] add to .env / your shell:  export KIMI_SRC=$SRC"
fi
