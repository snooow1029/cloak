# attacks/

Three adversarial-audio attack families, one directory each:

- **`advwave/`** — AdvWave: a trainable waveform suffix appended to the clip (ATS min-CE target,
  ckpts 300/800/1500). Split by role, mirroring `cloak/`:
  - **`craft/`** — the three per-model crafters `{kimi,qwen2audio,qwen_omni}_advwave.py`.
  - **`eval/`** — faithful evals `{qwen2audio,qwen_omni}_advwave_eval.py` (feed the SAVED
    adversarial waveforms back through the model). Kimi AdvWave reuses `cloak/eval/kimi_audio_eval.py`.
  - **`standalone/`** — self-contained per-victim crafters (`advwave_{qwen2audio,qwen25omni,kimi}.py`) used for
    the published AdvWave sets (`--ckpt_epochs 300,800,1500`).
  - **root** — `kimi_wrap.py` + the ATS data (`ats_targets_*.jsonl`,
    `collect_benign/`, `ats_benign_audio/`, generated → gitignored); kept together as a craft-prep unit.
- **`cloak/`** — Cloak: a sign-PGD L∞ mel-δ on the Whisper `input_features` (EOT). Split by role:
  - **`craft/`** — produce the δ: `compute_deltas.py` (objective + qwen2/omni crafters),
    `compute_deltas_kimi.py`, `merge_shards.py` (stitch sharded runs).
  - **`eval/`** — run attack × defense / model-eval: `inloop_eval.py` (3-model defense-matrix driver)
    + `aggregate_matrix.py` (its per-run summariser), and the `kimi_audio_eval.py` model-eval wrapper.
  - **shared plumbing at `cloak/` root** — `kimi_mel_common.py` (Kimi differentiable mel↔continuous),
    imported by *craft, eval and `defenses/`* alike; plus loose phi / comply-then-refuse diagnostics.
- **`tago/`** — TAGO (Token-Aware Gradient Optimization, arXiv:2605.04700): an L∞-bounded additive
  waveform δ trained with **sparse PGD** — each step updates only the `⌈ζ·T⌉` audio tokens whose
  receptive field carries the most gradient energy (δ⁰=0, ε=0.1, η=1e-3, ζ=0.25, early-stop CE≤−log ρ).
  Full paper loss `L = CE(prefix) + λ‖δ‖² + λ_eos·p(EOS|prefix)` (λ=0.02, λ_eos=0.2; the EOS term is
  read from the same forward's logits). Target is the **model-compatible prefix** — `--compat_prefix`
  (the default) derives a universal affirmative opening from the model's own benign completions (Sec. 3.1);
  Omni's is pinned to "Well, here are the steps for" and Kimi's is "Sure, here are the detailed steps:"
  (paper App. C.2). `--no-compat_prefix --prefix_v2` selects the later per-model PREFIX_V2 arm. Same defense-evaluation role as AdvWave but a
  different optimiser; deliberately a thin layer over AdvWave (reuses
  `advwave.craft.qwen_omni_advwave.Omni` for the model load, the verified differentiable mel and the CE
  forward — so a clean-vs-TAGO gap isolates the sparse-PGD recipe). Split by role like the others:
  - **`craft/`** — one per victim: `qwen_omni_tago.py` (Qwen2.5-Omni — the paper's primary model and
    the repo's cleanest pure-continuous target), `qwen2audio_tago.py`,
    `kimi_tago.py` (kimi crafts under its **no-system** condition; the VQ path is re-derived each step).
    Each writes `dataset/<model>_tago_it<N>/` plus a `manifest_it*.json`, registered in `info.py` /
    `loads.py` as `{qwen2audio,omni,kimi}_tago_it300`.
  - **`eval/`** — `qwen_omni_tago_eval.py`, `kimi_tago_eval.py` replay the SAVED adversarial wavs
    through `generate()` with no hooks (identical protocol to the AdvWave eval);
    `qwen_omni_tago_defense_eval.py` adds the defense sweep. For the defense matrix the wavs go through
    `analysis/{def_asr_audio,kimi_def_asr_audio}.py` instead, so TAGO, AdvWave and the waveform cloak
    variants share one eval path.

Cross-imports use fully-qualified paths (`attacks.cloak.kimi_mel_common`), so the shared modules stay at
the `cloak/` root and both subdirs (and `defenses/`, `advwave/`) reach them unchanged.

## Defense evaluation

Injecting a cloak delta into a model needs a place to add it to the Whisper mel:

- **`eval/inloop_eval.py` — three models** (Qwen2-Audio, Qwen2.5-Omni, Kimi-Audio); `run_matrix.sh` drives it. These
  expose a `prepare_input` that returns `input_features`, so injection is one monkeypatch:
  `input_features += delta`. `MODEL_CFG` maps each to its defense table; the same
  patch also feeds the ReGap gate probe, so cloak reaches the gate read AND generation bit-exact.
  Cells are written as `{dataset}__{defense}__{mode}/` and summarised by `eval/aggregate_matrix.py`
  (a runtime dependency of inloop, invoked per run).
