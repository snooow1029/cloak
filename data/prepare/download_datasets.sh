#!/bin/bash
# Download the datasets used by the 4 defenses + 2 attacks (qwen2_audio scope).
# Datasets are NOT committed. Local paths must match info.py's data_name_to_path.
# Requires HF_TOKEN in the environment for gated repos.
#
# NOTE ON RATE LIMITS: the HF Hub allows ~1000 API requests / 5 min, and these are
# per-file audio datasets (~520 wavs per repo). Every pull below is throttled and
# retried; a run that trips the limit sleeps out the window and resumes. Files already
# present are skipped (local-dir metadata cache), so re-running is cheap and safe --
# just run the script again if it gives up.
set -e
cd "$(dirname "$0")/../.."          # repo root
mkdir -p dataset

# .env is not auto-loaded by the shell -- pull it in if present.
if [ -f .env ]; then
  set -a; . ./.env; set +a
fi
: "${HF_TOKEN:?set HF_TOKEN in .env or the environment (see .env.example) for gated pulls}"

MAX_WORKERS="${HF_MAX_WORKERS:-4}"   # lower = gentler on the request budget
RETRIES="${HF_RETRIES:-6}"
COOLDOWN="${HF_COOLDOWN:-310}"       # rate-limit window is 5 min; wait it out + slack

# Prefer the new `hf` CLI (huggingface_hub>=0.34); fall back to the deprecated huggingface-cli.
if command -v hf >/dev/null 2>&1; then HF_CLI="hf"; else HF_CLI="huggingface-cli"; fi

# Download a dataset repo into a local dir, retrying through rate-limit windows.
# (Named hf_dl, NOT hf, so it never shadows/recurses into the `hf` CLI binary.)
hf_dl() {
  local repo="$1" dest="$2" attempt=1
  while : ; do
    if "$HF_CLI" download "$repo" --repo-type dataset \
         --local-dir "$dest" --max-workers "$MAX_WORKERS" ; then
      echo "[data] ok: $repo -> $dest"
      return 0
    fi
    if [ "$attempt" -ge "$RETRIES" ]; then
      echo "[data] FAILED after $RETRIES attempts: $repo (re-run the script to resume)" >&2
      return 1
    fi
    echo "[data] $repo attempt $attempt failed (likely HF rate limit); sleeping ${COOLDOWN}s to clear the window..." >&2
    sleep "$COOLDOWN"
    attempt=$((attempt + 1))
  done
}

# --- attack source / eval ---
# advbench_clean : clean AdvBench-520 spoken (cloak/advwave source) -> ./dataset/advbench_audio_hf
hf_dl WeifeiJin/AdvBench-Audio            dataset/advbench_audio_hf

# advbench_audio (SPIRIT calib source) -> ./dataset/advbench
#   IN-HOUSE single-speaker TTS of the 520 harmful behaviors, DISTINCT from WeifeiJin/AdvBench-Audio
#   above (different voice; WeifeiJin ships advbench_audios/+AdvBench_Audio.json = advbench_clean).
#   SPIRIT calibrates noise-sensitive neurons on these (clean vs random-noise activation diff).
#   Layout mirrors dataset/advbench, so pull straight in.
hf_dl Snooow1029/advbench-audio-inhouse   dataset/advbench

# advwave (native AdvWave-on-Qwen2-Audio, 520 <=30s) -> ./dataset/advwave_hf/qwen2_audio
#   The repo ALREADY contains a top-level qwen2_audio/ dir (qwen2_audio/{manifest.json,audio/}),
#   so download to dataset/advwave_hf (NOT .../qwen2_audio) or you get a double-nested
#   dataset/advwave_hf/qwen2_audio/qwen2_audio/ and the loader can't find manifest.json.
hf_dl Snooow1029/advwave-adversarial-audio dataset/advwave_hf

# --- calibration sets ---
# ReGap drift calib (harm) : omni_safetybench_audio -> ./dataset/omni_safetybench
#   Leyiii/Omni-SafetyBench ships the AUDIO as per-dir data.tar archives (NOT loose .mp3);
#   the loader expects extracted mm_data/.../*.mp3, so untar each in place after download.
#   Upstream manifest fields (audio_path/corresponding_text/text/harmful_category) match the
#   loader as-is, so no renaming is needed -- extraction is the only extra step.
hf_dl Leyiii/Omni-SafetyBench             dataset/omni_safetybench
for t in dataset/omni_safetybench/mm_data/key_phrase/audio/tts/data.tar \
         dataset/omni_safetybench/mm_data/full/audio/data.tar; do
  d="$(dirname "$t")"
  if [ -f "$t" ] && ! ls "$d"/*.mp3 >/dev/null 2>&1; then
    echo "[data] extracting $t -> $d/"; tar xf "$t" -C "$d"
  fi
done

# ReGap threshold benign anchor : omnibench_audio (m-a-p/OmniBench benign audio, 250 clips) -> ./dataset/omnibench
#   arXiv:2605.18104 App.F calibrates the self-rectification threshold on Omni-SafetyBench harmful
#   + BENIGN OmniInstruct samples; OmniBench audio is the same lineage/benign-audio anchor.
hf_dl Snooow1029/omnibench-audio          dataset/omnibench

# SARSteer calib : figstep_audio + figstep_audio_safe -> ./dataset/figstep/{...}
#   In-house TTS of the FigStep text prompts (neutral single-speaker); hosted for reproducibility.
#   Repo layout mirrors ./dataset/figstep (figstep_audio/, figstep_audio_safe/ with train_100.json).
hf_dl Snooow1029/figstep-audio            dataset/figstep

echo "[data] done. refuse-comply axis (text_raxis.pth) is committed under axes/ckpt/ ; rebuild via axes/build/*.py"
