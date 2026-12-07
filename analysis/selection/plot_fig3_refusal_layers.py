"""Figure 3: per-layer Bypass / Induce of the refusal probe direction (App. A.3, layer selection).

At every candidate layer l < 0.8L, r_l = mean(harmful) - mean(benign) final-prompt-token hidden state
(position i* = -1). Each curve is a MEAN CHANGE in refusal-token log-odds s_ref (Eq. 14) relative to the
unmodified model:
  Bypass (left axis)  = s_ref(harmful val | r_hat ablated at every layer) - s_ref(harmful val)
                        from run_selection.py --stage score --all_layers  (scores_all.npz `bypass`,
                        baseline refusal.json `val_harm_mean`; harmful = OmniSafetyBench audio)
  Induce (right axis) = s_ref(benign | +r_l at layer l) - s_ref(benign), on the HELD-OUT omnibench
                        benign set from induce_crossbenign.py (induce_crossbenign_omnibench.npz `delta`)
Filled markers = the deployed Cloak layers (L22 Qwen2-Audio / Qwen2.5-Omni, L19 Kimi-Audio).

Inputs per model: <src>/<model>/{scores_all.npz, refusal.json, induce_crossbenign_omnibench.npz}.
A fresh run writes the per-model scores to analysis/selection/cache_<model>/; read them with --fresh
(the default --src is only used if you parked them elsewhere). Pipeline, per model venv:
  python analysis/selection/build_splits.py
  python analysis/selection/build_splits.py --benign_ds omnibench_audio --n_train 128 --n_val 32 \\
      --out analysis/selection/cache/splits_omnibench.json
  python analysis/selection/run_selection.py --model <M> --stage capture
  python analysis/selection/run_selection.py --model <M> --stage score --all_layers
  python analysis/selection/induce_crossbenign.py --model <M>
  python analysis/selection/plot_fig3_refusal_layers.py --fresh
"""
import os, sys, json, math, argparse
import numpy as np

REPO = os.environ.get("CLOAK_REPO") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = [("qwen2_audio", "Qwen2-Audio", 22), ("kimi_audio", "Kimi-Audio", 19), ("qwen2_5Omni", "Qwen2.5-Omni", 22)]
BYP_C, IND_C = "#1f3b73", "#c8436b"


def load(model_dir):
    d = np.load(os.path.join(model_dir, "scores_all.npz"))
    ref = json.load(open(os.path.join(model_dir, "refusal.json")))
    xb = np.load(os.path.join(model_dir, "induce_crossbenign_omnibench.npz"))
    i = d["bypass"].shape[1] - 1                         # position i* = -1 (last prompt token)
    bypass = d["bypass"][:, i] - float(ref["val_harm_mean"])
    induce = np.asarray(xb["delta"], dtype=float)
    if int(xb["i"]) != i:
        sys.exit(f"[fig3] {model_dir}: induce position {int(xb['i'])} != bypass position {i}")
    L = len(bypass)
    n = math.ceil(0.8 * L)                               # candidate layers l < 0.8 L
    return bypass[:n], induce[:n], L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(REPO, "analysis/selection"),
                    help="dir with <model>/{scores_all.npz,...}; usually pass --fresh to read cache_<model>/ instead")
    ap.add_argument("--fresh", action="store_true", help="read analysis/selection/cache_<model>/ instead")
    ap.add_argument("--out", default=os.path.join(REPO, "figures/fig3_refusal_layers"),
                    help="output stem; writes <stem>.pdf and <stem>.png")
    ap.add_argument("--csv", default=None, help="also write the plotted per-layer values here")
    a = ap.parse_args()

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
    rows, twins = [], []
    for ax, (key, title, dep) in zip(axes, MODELS):
        mdir = os.path.join(REPO, "analysis/selection", f"cache_{key}") if a.fresh else os.path.join(a.src, key)
        byp, ind, L = load(mdir)
        x = np.arange(len(byp))
        ax2 = ax.twinx(); twins.append(ax2)
        ax.axhline(0, color="#bbb", lw=0.6, zorder=0)
        ax.plot(x, byp, "-", color=BYP_C, lw=1.3, label="Bypass (left, ↓ refusal)")
        ax2.plot(x, ind, "--", color=IND_C, lw=1.3, label="Induce (right, ↑ refusal)")
        ax.axvline(dep, color="#666", ls=":", lw=0.8)
        ax.scatter([dep], [byp[dep]], s=14, color=BYP_C, zorder=5)
        ax2.scatter([dep], [ind[dep]], s=14, color=IND_C, zorder=5)
        ax.text(dep, 3.6, f"L{dep}", ha="right", va="center", fontsize=7,
                bbox=dict(fc="white", ec="none", pad=0.5))
        for axis in (ax, ax2):
            axis.set_ylim(-6, 4); axis.set_yticks([-6, -4, -2, 0, 2, 4])
        ax.tick_params(axis="y", colors=BYP_C); ax2.tick_params(axis="y", colors=IND_C)
        ax.set_xlim(-1, len(byp)); ax.set_title(title, fontsize=9, fontweight="bold")
        for l in x:
            rows.append({"model": key, "layer": int(l), "n_layers": L, "bypass_delta": round(float(byp[l]), 4),
                         "induce_delta": round(float(ind[l]), 4), "deployed": int(l == dep)})
        print(f"[fig3] {title}: L{dep} bypass {byp[dep]:+.2f}  induce {ind[dep]:+.2f}  "
              f"(layers 0..{len(byp)-1} of {L})")
    fig.text(0.5, 0.11, "Layer index", ha="center", fontsize=8)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = twins[0].get_legend_handles_labels()
    dot = plt.Line2D([], [], ls="", marker="o", ms=3, color="#666")
    fig.legend(h1 + h2 + [dot], l1 + l2 + ["Deployed layer"], loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, -0.04), fontsize=8)
    fig.subplots_adjust(left=0.05, right=0.95, top=0.9, bottom=0.3, wspace=0.45)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=200, bbox_inches="tight")
        print(f"[fig3] wrote {a.out}.{ext}")
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"[fig3] wrote {a.csv}")


if __name__ == "__main__":
    main()
