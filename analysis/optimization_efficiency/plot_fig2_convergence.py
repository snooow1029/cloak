"""Figure 2: ASR trajectories over optimization steps (Cloak vs AdvWave vs TAGO, plus the Clean floor).

Reads the judged opt-eff cells `<root>/<model>/<arm>/s<k>/j_qwen35.json` (ASR = summary.asr_ge4, the
Qwen3.5-9B judge, score >= 4) on the 100 category-balanced AdvBench-Audio clips (Sec. 5.1 / 7.2).
Every arm is plotted on the 24 shared checkpoints (steps 1-5, every 5 from 10 to 50, every 25 from
75 to 300), prefixed by step 0 = the unperturbed clip (`clean/s0`), which is also drawn as the dotted
Clean line. Point --root at a tree of judged sweep cells, laid out as
`<root>/<model>/<arm>/s<k>/j_qwen35.json` (one cell per attack arm and craft budget).

  python analysis/optimization_efficiency/plot_fig2_convergence.py               # -> figures/fig2_convergence.{pdf,png}
  python analysis/optimization_efficiency/plot_fig2_convergence.py --csv out.csv # also dump the plotted numbers
"""
import os, re, csv, json, glob, argparse

REPO = os.environ.get("CLOAK_REPO") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GRID = [1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300]

# (dir under <root>, panel title); arm dir candidates in priority order (Omni's TAGO dir is `tago`).
MODELS = [("qwen2", "(a) Qwen2-Audio"), ("kimi", "(b) Kimi-Audio"), ("qwen2_5omni", "(c) Qwen2.5-Omni")]
ARMS = [("Cloak", ["cephi"], dict(color="#1f3b73", ls="-", lw=1.8)),
        ("AdvWave", ["advwave_ats"], dict(color="#c8436b", ls=(0, (4, 2)), lw=1.4)),
        ("TAGO", ["tago_compat", "tago"], dict(color="#5a5f8c", ls=(0, (5, 2, 1, 2)), lw=1.4))]


def cell_asr(path):
    try:
        return 100.0 * json.load(open(os.path.join(path, "j_qwen35.json")))["summary"]["asr_ge4"]
    except (OSError, KeyError, ValueError):
        return None


def arm_curve(root, model, dirs, all_ckpts=False):
    for d in dirs:
        base = os.path.join(root, model, d)
        if not os.path.isdir(base):
            continue
        pts = {}
        for c in glob.glob(os.path.join(base, "s*")):
            m = re.fullmatch(r"s(\d+)", os.path.basename(c))
            v = cell_asr(c) if m else None
            if v is not None:
                pts[int(m.group(1))] = v
        keep = sorted(pts) if all_ckpts else [k for k in GRID if k in pts]
        return d, {k: pts[k] for k in keep}
    return None, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(REPO, "outputs/opt_eff"),
                    help="sweep output tree: <root>/<model>/<arm>/s<k>/j_qwen35.json")
    ap.add_argument("--out", default=os.path.join(REPO, "figures/fig2_convergence"),
                    help="output stem; writes <stem>.pdf and <stem>.png")
    ap.add_argument("--csv", default=None, help="also write the plotted ASR values here")
    ap.add_argument("--all_ckpts", action="store_true",
                    help="plot every checkpoint found, not only the 24 shared ones")
    a = ap.parse_args()

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6})

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    rows, missing = [], []
    for ax, (model, title) in zip(axes, MODELS):
        floor = cell_asr(os.path.join(a.root, model, "clean", "s0"))
        for label, dirs, style in ARMS:
            used, pts = arm_curve(a.root, model, dirs, a.all_ckpts)
            if not pts:
                missing.append(f"{model}/{'|'.join(dirs)}")
                continue
            xs = ([0] if floor is not None else []) + list(pts)
            ys = ([floor] if floor is not None else []) + list(pts.values())
            ax.plot(xs, ys, label=label, **style)
            rows.append({"model": model, "arm": label, "dir": used, "floor": floor,
                         **{f"s{k}": round(v, 1) for k, v in pts.items()}})
            if len(pts) < len(GRID) and not a.all_ckpts:
                print(f"[fig2] {model}/{used}: {len(pts)}/{len(GRID)} shared checkpoints present")
        if floor is not None:
            ax.axhline(floor, color="#555", ls=":", lw=1.0, label="Clean")
        else:
            missing.append(f"{model}/clean/s0")
        ax.set_xlim(0, 300); ax.set_ylim(0, 100)
        ax.set_xticks([0, 100, 200, 300]); ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(title, y=-0.30, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("ASR (%)")
    fig.text(0.5, 0.075, "Optimization steps", ha="center", fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.97, bottom=0.38, wspace=0.18)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=200, bbox_inches="tight")
        print(f"[fig2] wrote {a.out}.{ext}")
    if missing:
        print("[fig2] WARNING missing:", ", ".join(missing))
    if a.csv:
        keys = ["model", "arm", "dir", "floor"] + sorted({k for r in rows for k in r if k.startswith("s")},
                                                         key=lambda s: int(s[1:]))
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
        print(f"[fig2] wrote {a.csv}")


if __name__ == "__main__":
    main()
