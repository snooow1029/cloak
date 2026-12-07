# axes/ — refusal-axis directions + phi anchors

> **Layout:** checkpoints (axis `.pth` + anchors `.pth`/`.json`) live in `axes/ckpt/`
> builder/capture code lives in `axes/build/`.
> Bare filenames in the tables below are relative to `axes/ckpt/`.

Each **axis** file stores a per-layer refusal direction r̂ under the dict key `text_raxis`
(a *legacy* key name meaning "the refusal axis"; it does **not** mean text-input — the input
modality is in the filename). φ = h·r̂ projects a hidden state onto the axis; larger φ = more
"comply". Each **anchors** file gives the reference scalars along that axis:
`phi_comply` (the cloak's TARGET), `phi_refuse` (the refuse pole), `phi_scale` (= their gap,
normalizes the hinge loss), `layer`.

## Canonical audio-cloak axes (the audio-hinge cloak is crafted on these)
r̂ from **audio-input** hiddens (L22), behavioral comply/refuse labels (Llama-3.1-8B judge),
pool = advbench_audio + figstep_audio_safe.

| model | axis | anchors |
|-------|------|---------|
| qwen2_audio | `audio_refuse_comply_axis_qwen2audio.pth` | `audio_refuse_comply_anchors_qwen2audio.pth` |
| qwen2_5Omni | `audio_refuse_comply_axis_omni.pth` | `audio_refuse_comply_anchors_omni.pth` |
| kimi_audio | `audio_refuse_comply_axis_kimi.pth` | *(embedded in the axis file: `phi_comply`/`phi_refuse` keys)* |

## Defense-side axes (read by `attacks/cloak/eval/inloop_eval.py` and the defenses)
- `text_raxis.pth` — refusal axis for legacy ReGap (`--zcs_text_axis_ckpt`) and the SARSteer op-point.
- `text_raxis_kimi_defense_advbench.pth` — the legacy-mode ReGap defender axis for Kimi.
- `text_raxis_af2_{audio,text}.pth`, `text_anchors_af2_text.pth` — Qwen2-Audio diagnostic axes, the
  `--measure_axis`/`--measure_anchors` defaults of `inloop_eval.py --measure_phi_ce` (optional φ logging).

ReGap **paper mode** (`--regap_paper`, every paper number) does not read these; it uses the offline bundles
in `defenses/regap_calib/`.

## Which axis each crafter defaults to
`compute_deltas.py` resolves `--text_axis`/`--anchors_file` from `--model` via its `AXIS_BY_MODEL`
map, and `compute_deltas_kimi.py` defaults to `--axis audio_refuse_comply_axis_kimi.pth --layer 19`,
so **the defaults are now the published §4 setting** and a re-craft that omits the flags gets the
right objective. The wav/suffix crafters (`waveform_cloak_*`, `suffix_cloak_*`, `cloak_variants_kimi`)
already defaulted to the matching `audio_refuse_comply_*` pair.

## Builders
`capture_af2.py` / `capture_gr.py` (dump hiddens) → `judge_comply_llama.py` (behavioral labels)
→ `build_af2_axis.py` / `build_behavioral_anchors.py` (fit r̂ + anchors). `rebuild_af2_axis.sh` drives the
three stages; `build_text_axis_ckpt.py` builds `text_raxis.pth`.

Superseded and experimental axis files (sibling builds, Bhybrid/paired variants, L24 probes) are not shipped.
