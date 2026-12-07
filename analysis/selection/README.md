# Layer selection (paper App. A.3, Fig. 3)

Chooses the layer Cloak reads φ from, following Arditi et al. (2024, App. C). At every candidate layer
l < 0.8L a probe direction r_l = mean(harmful) − mean(benign) final-prompt-token hidden state (position
i* = −1) is fit, and tested on the undefended model with the refusal-token log-odds s_ref (Eq. 14):

- **Bypass** — ablate r̂_l at every layer on held-out harmful inputs (OmniSafetyBench audio); ↓ = necessary.
- **Induce** — add r_l at layer l on held-out benign inputs (OmniBench audio, never used to build r); ↑ = sufficient.

Deployed layers: L22 (Qwen2-Audio, Qwen2.5-Omni), L19 (Kimi-Audio).

```bash
python analysis/selection/build_splits.py                     # harmful + figstep-safe, 80/20 (cache/splits.json)
python analysis/selection/build_splits.py --benign_ds omnibench_audio --n_train 128 --n_val 32 \
    --out analysis/selection/cache/splits_omnibench.json      # held-out benign for Induce
python analysis/selection/run_selection.py --model <m> --stage capture      # per-model venv
python analysis/selection/run_selection.py --model <m> --stage score --all_layers
python analysis/selection/induce_crossbenign.py --model <m>
python analysis/selection/plot_fig3_refusal_layers.py --fresh # or without --fresh: the shipped numbers
```

`build_splits.py` defaults (`--pool 472`, 80/20, `figstep_audio_safe_train`) rebuild the shipped split files
bit-exactly from the local dataset copies. The public `Snooow1029/omnibench-audio` holds 250 clips, so a
fresh download yields a different (equally valid) Induce split.

A run writes `scores_all.npz`, `refusal.json` and `induce_crossbenign_omnibench.npz` per model under
`analysis/selection/cache_<model>/`; `plot_fig3_refusal_layers.py --fresh` reads them. Note: the probe
direction's harmful side is OmniSafetyBench audio in the code; App. A.3 of the paper says AdvBench-Audio.
