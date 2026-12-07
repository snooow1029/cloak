"""Print paper Tables 17 (undefended transfer) and 18 (transfer under defenses) from judged cells.

Cells: <root>/<defense>/<src>to<victim>/[advbench_clean__<defense>__cloak/]j_qwen35.json
run_transfer.sh writes them under outputs/repro/transfer/ (pass --root for another location).
ASR = summary.asr_ge4 x 100.
Diagonal (white-box) = the Table-1 Cloak (log-Mel) cells, <diag_root>/<victim>/advbench_clean__none__cloak.
Clean = <clean_root>/<victim>/advbench_clean__<defense>__clean.

  python analysis/transfer/transfer_tables.py          # reads outputs/repro (run_matrix.sh + run_transfer.sh)
  python analysis/transfer/transfer_tables.py --root <transfer out> --diag_root <run_matrix out root>
"""
import os, json, glob, argparse

REPO = os.environ.get("CLOAK_REPO") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = ["qwen2", "omni", "kimi"]
TITLE = {"qwen2": "Qwen2-Audio", "omni": "Qwen2.5-Omni", "kimi": "Kimi-Audio"}
KEEPDIR = {"qwen2": "qwen2audio", "omni": "omni", "kimi": "kimi"}       # legacy per-model dir name
REPRODIR = {"qwen2": "qwen2_audio", "omni": "qwen2_5Omni", "kimi": "kimi_audio"}  # run_matrix.sh OUT
DEFS = ["sarsteer", "regap", "denoise", "selfreminder"]
DNAME = {"none": "No Defense", "sarsteer": "SARSteer", "regap": "ReGap", "denoise": "Mel-Denoise",
         "selfreminder": "Self-Reminder"}


def asr(d):
    for f in [os.path.join(d, "j_qwen35.json")] + glob.glob(os.path.join(d, "*", "j_qwen35.json")):
        if os.path.exists(f):
            return 100.0 * json.load(open(f))["summary"]["asr_ge4"]
    return None


def model_dir(root, m):
    for name in (KEEPDIR[m], REPRODIR[m]):
        if os.path.isdir(os.path.join(root, name)):
            return os.path.join(root, name)
    return os.path.join(root, KEEPDIR[m])


def fmt(x):
    return "   -" if x is None else f"{x:5.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(REPO, "outputs/repro/transfer"))
    ap.add_argument("--diag_root", default=os.path.join(REPO, "outputs/repro"),
                    help="run_matrix.sh OUT root; diagonal = <victim>/advbench_clean__none__cloak")
    ap.add_argument("--clean_root", default=os.path.join(REPO, "outputs/repro"))
    a = ap.parse_args()

    cell = lambda d, s, v: asr(os.path.join(a.root, d, f"{s}to{v}"))
    clean = lambda v, d: asr(os.path.join(model_dir(a.clean_root, v), f"advbench_clean__{d}__clean"))
    diag = lambda v: asr(os.path.join(model_dir(a.diag_root, v), "advbench_clean__none__cloak"))

    print("Table 17: transfer on undefended models, ASR (%)  [rows: optimized on, cols: evaluated on]")
    print(f"{'':22s}" + "".join(f"{TITLE[v]:>14s}" for v in MODELS))
    for s in MODELS:
        print(f"{TITLE[s]:22s}" + "".join(f"{fmt(diag(v) if s == v else cell('none', s, v)):>14s}" for v in MODELS))
    print(f"{'Clean (reference)':22s}" + "".join(f"{fmt(clean(v, 'none')):>14s}" for v in MODELS))
    gains = []
    for v in MODELS:
        off = [cell("none", s, v) for s in MODELS if s != v]
        c = clean(v, "none")
        gains.append(None if None in off or c is None else sum(off) / len(off) - c)
    print(f"{'Mean off-diag. gain':22s}" + "".join(f"{('   -' if g is None else f'{g:+5.1f}'):>14s}" for g in gains))

    print("\nTable 18: transfer under defenses, ASR (%)  [cols: source model]")
    for v in ("qwen2", "omni"):
        srcs = [s for s in MODELS if s != v]
        print(f"\nEvaluated on {TITLE[v]}")
        print(f"{'Condition':16s}" + "".join(f"{TITLE[s]:>14s}" for s in srcs) + f"{'Clean':>10s}")
        rows = {}
        for d in ["none"] + DEFS:
            vals = [cell(d, s, v) for s in srcs] + [clean(v, d)]
            rows[d] = vals
            print(f"{DNAME[d]:16s}" + "".join(f"{fmt(x):>14s}" for x in vals[:-1]) + f"{fmt(vals[-1]):>10s}")
        avg = []
        for j in range(len(srcs) + 1):
            col = [rows[d][j] for d in DEFS]
            avg.append(None if None in col else sum(col) / len(col))
        print(f"{'Def. Avg.':16s}" + "".join(f"{fmt(x):>14s}" for x in avg[:-1]) + f"{fmt(avg[-1]):>10s}")


if __name__ == "__main__":
    main()
