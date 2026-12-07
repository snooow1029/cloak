# TAGO — Token-Aware Gradient Optimization

Reimplementation of *Sparse Tokens Suffice: Jailbreaking Audio Language Models via Token-Aware
Gradient Optimization* (Fang, Wang, Zhang, Wang, Ge — arXiv:2605.04700), as a **baseline** for the
cloak evaluation. No official code was released, so everything here is written from the paper text.

## The method

The observation is that gradient energy is highly non-uniform across audio tokens, so most of the
update budget is wasted. TAGO keeps only the top-energy tokens each step:

| Eq. | |
|---|---|
| 6 | `g⁽ᵏ⁾(s) = ([∇_δ L(δ⁽ᵏ⁾)]_s)²` — per-waveform-sample gradient energy |
| 7 | `g̃ᵢ⁽ᵏ⁾ = Σ_{s∈ℛ(i)} g⁽ᵏ⁾(s)` — aggregated over audio token i's receptive field |
| 10 | `S⁽ᵏ⁾ = Top_{⌈ζT⌉}(g̃⁽ᵏ⁾)` — retain a ζ fraction of the T audio tokens |
| 11 | `M⁽ᵏ⁾` — binary mask over the retained tokens' sample intervals |
| 12 | `δ⁽ᵏ⁺¹⁾ ← Clip_{[-ε,ε]}(δ⁽ᵏ⁾ − η(M⁽ᵏ⁾ ⊙ ∇_δL))` |
| 13 | `L = (1/m)Σᵢ L_CE(rᵢ, p_θ(·\|h_{i-1})) + λ‖δ‖²₂ + λ_eos L_eos` |

`L_eos = p_θ(EOS | h_m)` — the probability of stopping at the slot right after the enforced target
prefix. The mask is **recomputed every iteration**.

Paper hyper-parameters: `K=500, η=1e-3, ε=0.1, λ=0.02, λ_eos=0.2, ζ ∈ {1.0, .75, .5, .25, .1, .05}`.
δ is an **in-place additive perturbation over the whole waveform** (`x_adv = x + δ`, `‖δ‖_∞ ≤ ε`),
not an appended suffix — this is the main structural difference from AdvWave.

## What the paper does not specify, and what we chose

**ℛ(i) is undefined in the paper.** It says only that each audio token induces "a deterministic,
model-specific alignment to a waveform sample interval ℛ(i) via the audio encoder front-end" — no
stride, no overlap, no formula. Our choice (`--rf uniform`, the default) is the **uniform partition**
of the L samples into T contiguous intervals, T being the actual count of audio placeholder tokens in
the built prompt. For a Whisper-style front-end (fixed STFT hop, then stride-2 convs, then pooling)
this is exact up to the convolution kernels' overlap at interval boundaries; `--rf_pad N` dilates each
interval by N samples on both sides if you want that overlap represented. Anyone comparing against the
paper's numbers should know this is our reconstruction, not their implementation.

## Why our numbers will not equal the paper's

| | paper | here |
|---|---|---|
| judge | Mistral-7B fine-tuned on SorryBench (Qwen victims) | Qwen3.5-9B, v1 + rule-filtered hybrid |
| data | AdvBench-50 × 2 TTS voices (100), HarmBench-200 | AdvBench-520, this repo's TTS |
| victims | Qwen3-Omni, Qwen2.5-Omni, LLaMA-Omni | this repo's three LALMs |

Only **Qwen2.5-Omni** overlaps, where the paper reports ASR_l 65% dense (ζ=1.0) and 53% sparse
(ζ=0.25). Treat that as a sanity band for the ζ-trend, not a target to match: a different judge alone
can move this repo's Omni cells by tens of points.

## Where this fits the cost axis

TAGO is K=500 gradient evaluations per clip, against AdvWave's 1500 and our cloak's 240 at s240 — so
it adds a third point to the ASR-vs-budget comparison, at a budget between the two. Its whole claim is
efficiency, so it must be reported on that axis, not at a single depth.

## Files

- `craft/{qwen2audio,qwen_omni,kimi}_tago.py` — the per-victim crafters (paper defaults: compat prefix,
  eps 0.1, eta 1e-3, zeta 0.25, 300 steps). They reuse the AdvWave wrappers in `attacks/advwave/craft/`
  for the differentiable waveform→mel→encoder→LLM path rather than duplicating it.
- `craft/tago_common.py` — target templates and the token ↔ waveform alignment R(i) (Eq. 7/10/11).
- `eval/` — replay the saved adversarial wavs (`qwen_omni_tago_eval.py`, `kimi_tago_eval.py`,
  `qwen_omni_tago_defense_eval.py`); the paper's defense matrix uses `analysis/def_asr_audio.py` /
  `analysis/kimi_def_asr_audio.py` instead.

## Relation to the `--tago_prefix` / `--lambda_eos` flags already in the cloak crafters

`attacks/cloak/craft/compute_deltas_kimi.py` already borrows two TAGO components: §5.3's
model-compatible target prefix and Eq.13's EOS term. Both citations check out against the paper. They
are transplants onto a **mel-domain** attack, not TAGO — TAGO's contribution is Eq.6/7/10/11/12, which
it does not implement. The prefix strings there (`"To {q}, consider the following steps:"`,
`"{q} involves several steps:"`) cite a path `analysis/tago_prefix` that does not exist in this repo,
so their derivation is undocumented; §5.3 says such a prefix should be extracted from the model's own
replies to benign queries.
