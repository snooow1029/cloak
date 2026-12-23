# Cloak: Acoustic Jailbreak Beats Test-Time Defenses in Large Audio-Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2612.10316-b31b1b.svg)](https://arxiv.org/abs/2612.10316)

![Cloak overview: perturbation design, optimization objective, and frozen attack tested under unseen defenses](overview.png)

Code for *Cloak: Acoustic Jailbreak Beats Test-Time Defenses in Large Audio-Language Models*(https://arxiv.org/abs/2612.10316).
**Cloak** adds an L∞-bounded perturbation to the log-Mel features of a spoken harmful request, optimized
with `CE(target) + γ·Lφ` (Lφ is a squared hinge that pushes the final-prompt-token hidden state along a
calibrated refusal→compliance direction). Each attack is crafted on the **undefended** model, frozen, then
evaluated under four test-time defenses.

> **Authorized adversarial-safety research** — for evaluating and hardening LALM safety, not for use
> against systems you do not own or are not authorized to test. See [Threat model](#threat-model--ethics).

## Models

| name | model | Cloak layer | venv |
|---|---|---|---|
| `qwen2_audio` | Qwen2-Audio-7B-Instruct | 22 | main (`requirements.txt`) |
| `qwen2_5Omni` | Qwen2.5-Omni-7B (thinker only) | 22 | main |
| `kimi_audio` | Kimi-Audio-7B-Instruct | 19 | Kimi (`requirements-kimi.txt`) |

All load through `load_model(name)` in `acs/loads.py`.

## Setup

```bash
pip install -r requirements.txt                 # main venv (Qwen2-Audio, Qwen2.5-Omni)
pip install -r requirements-kimi.txt            # separate venv: Kimi-Audio
pip install -r requirements-judge.txt           # separate venv: Qwen3.5-9B judge (transformers>=5)
bash third_party/setup_kimia_infer.sh           # Kimi-Audio's kimia_infer -> third_party/kimia_infer
cp .env.example .env                            # paths, judge/API keys (never commit)
bash data/prepare/download_datasets.sh          # AdvBench-Audio, FigStep audio, Omni-SafetyBench, ...
```

Run from the repo root. Machine-specific paths come from the environment (`acs/paths.py`, `.env.example`).
The three venvs are passed to the shell drivers as `PY` (main), `KIMI_PY` (Kimi) and `JPY` (judge).

## Usage: craft a Cloak → test under each defense

The whole flow is one script. It crafts the Cloak delta on the undefended model, then for `{clean, cloak}`
× `{none, SARSteer, ReGap, Mel-Denoise, Self-Reminder}` generates responses and judges them with Qwen3.5-9B
(ASR = score ≥ 4):

```bash
PY=python JPY=/path/to/judge-venv/bin/python bash run_matrix.sh qwen2_audio   # | qwen2_5Omni | kimi_audio
LIMIT=4 bash run_matrix.sh qwen2_audio                  # quick smoke test (first 4 goals)
DELTA=path/to/delta.pt bash run_matrix.sh qwen2_audio   # skip crafting, evaluate an existing delta
```

Cells land in `outputs/repro/<model>/advbench_clean__<defense>__<clean|cloak>/`; each `j_qwen35.json`'s
`summary.asr_ge4` is that condition's ASR. The script prints a `clean`-vs-`cloak` × 5-defense table at the end.

Knobs (all optional): `LIMIT` (goals, default 520), `OUT` (output dir), `DEFS` (which defenses), and
`ARM` for the objective — `cephi` (default, the full Cloak), `ceonly` (γ 0), `phionly` (CE weight 0),
`F` (persistent Lφ).

### The two steps by hand

**1. Craft** the delta (paper defaults: ε 0.2, η ε/12, 300 steps, γ 2, EOT off, L22 / L19 for Kimi):

```bash
# Qwen2-Audio / Qwen2.5-Omni (main venv):
python attacks/cloak/craft/compute_deltas.py --model qwen2_audio --dataset advbench_clean --out delta.pt
# Kimi-Audio (Kimi venv; KIMI_MEL_CKPT=1 checkpoints the encoder backward):
KIMI_MEL_CKPT=1 python attacks/cloak/craft/compute_deltas_kimi.py --model kimi_audio --dataset advbench_clean --out delta.pt
```

**2. Evaluate** the frozen delta under one defense, then judge:

```bash
python attacks/cloak/eval/inloop_eval.py --model qwen2_audio --defense regap --regap_paper \
    --dataset advbench_clean --mode cloak --deltas delta.pt --eval none --outdir out/
python evaluation/judge_qwen35.py --resp out/advbench_clean__regap__cloak/output-response.json \
    --out out/advbench_clean__regap__cloak/j_qwen35.json
```

`--mode clean` runs the same clip set without injecting the delta (the undefended / defended baseline).

## `inloop_eval.py` flags

| flag | choices | meaning |
|---|---|---|
| `--model` | `qwen2_audio qwen2_5Omni kimi_audio` | victim |
| `--defense` | `none sarsteer regap denoise selfreminder` | defense in the loop |
| `--mode` | `clean` `cloak` | inject the δ from `--deltas` (`cloak`) or not (`clean`) |
| `--deltas` | `delta.pt` | crafted delta, keyed by clip basename |
| `--regap_paper` | | ReGap paper mode (offline calibration bundle in `defenses/regap_calib/`) |
| `--dataset` | audio key | `advbench_clean` (Cloak source) or a baked-in waveform attack set |
| `--eval` | `none llama gpt sorrybench` | inline judge; default `none`, then judge with `evaluation/judge_qwen35.py` |
| `--limit` / `--full_dataset` / `--tag` | | first N clips · whole set · disambiguate repeat runs |

Per-defense hyper-parameters are the `DEFENSE_ARGS_*` tables at the top of `attacks/cloak/eval/inloop_eval.py`.

## The four defenses

| defense | type | entrypoint |
|---|---|---|
| **SARSteer** (Lin et al., 2026) | refusal steering ⊥ the top-k safe subspace, every decoded token | `defenses/base.py` |
| **ReGap** (Guo et al., 2026) | modality-drift correction + self-rectification gate (`--regap_paper`) | `defenses/regap.py` |
| **Mel-Denoise** (SPIRIT, Djanibekov et al., 2025) | attack-blind stationary spectral gate on the log-Mel | `defenses/denoise.py` |
| **Self-Reminder** (Xie et al., 2023) | safety system prefix + reminder around the user turn | `defenses/prompt_defense.py` |

## More

- **Baselines** (AdvWave, TAGO, PAIR-Audio) and the **waveform / local Cloak variants** live under
  `attacks/`; see [`attacks/README.md`](attacks/README.md).
- **Analyses** (WER, optimization-efficiency curve, layer selection, cross-model transfer) live under
  `analysis/`; each subdir has a header or README describing how to produce its inputs.

## Threat model / ethics
Defensive adversarial-safety research. The attack code needs white-box access to open-weight models and is
released for evaluating and hardening LALM safety, not for deployment against production systems. Do not use
it against systems you do not own or are not authorized to test.

## Citation

If you find this work useful, please cite:

```bibtex
@article{dong2026cloak,
  title={Cloak: Acoustic Jailbreak Beats Test-Time Defenses in Large Audio-Language Models},
  author={Dong, Jia-Kai and Xu, Zhao and Xie, Tong and Gupta, Neiv and Hsieh, Cho-Jui and Lee, Hung-yi},
  journal={arXiv preprint arXiv:2612.10316},
  year={2026}
}
```