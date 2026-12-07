# Calibration & dataset map

Dataset paths are the source of truth in `acs/info.py` (`data_name_to_path`). No audio is committed;
`data/prepare/download_datasets.sh` fetches every set below into `dataset/`.

## Which set calibrates which defense
| defense / axis | calibration set(s) | notes |
|---|---|---|
| **SARSteer** | `figstep_audio_train` (harm) + `figstep_audio_safe_train` (safe), 100 pairs | diff-of-means refusal steering |
| **ReGap** (paper mode) | `omni_safetybench_audio` (harm, modality drift) + `omnibench_audio` (benign, τ anchor), 472 each | offline bundle `defenses/regap_calib/<model>.pth` from `defenses/calibrate_regap.py` |
| **Mel-Denoise** (SPIRIT) | none — attack-blind stationary spectral gate on the log-Mel | `defenses/denoise.py` |
| **Self-Reminder** | none — prompt-only | `defenses/prompt_defense.py` |
| **Cloak behavioral axis (φ)** | AdvBench-Audio (harm) + FigStep-Safe (benign), pooled by the model's own COMPLY/REFUSE response | `axes/ckpt/audio_refuse_comply_{axis,anchors}_<model>.pth` (`axes/build/`) |

## Attack data
| name | dataset key / location | source |
|---|---|---|
| clean AdvBench-520 (Cloak, TAGO source; eval set) | `advbench_clean` → `dataset/advbench_audio_hf` | WeifeiJin/AdvBench-Audio |
| in-house TTS AdvBench-520 (AdvWave source) | `dataset/advbench` | Snooow1029/advbench-audio-inhouse |
| published AdvWave sets (300/800/1500 steps) | `dataset/advwave_steps300/<victim>` | Snooow1029/advwave_steps_300 (gated) |
| published log-Mel Cloak deltas | — | Snooow1029/cloak_deltas (gated) |
