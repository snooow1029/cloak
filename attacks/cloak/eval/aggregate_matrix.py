"""Aggregate inloop_eval cells into ONE summary CSV — the partner-facing verification table.

Scans <dir> for cells `{dataset}__{defense}__{mode}/` (written by attacks/cloak/eval/inloop_eval.py) and
builds a matrix: ROWS = condition (clean / advwave / cloak(params)), COLUMNS = defense, each defense
split into THREE sub-columns {llama, sorry, gpt}. Missing cells stay blank. Idempotent — re-run it
after every inloop_eval and it refills whatever is now present (inloop_eval also calls it for you).

Cell value:
  llama / gpt  -> "asr_ge4/score5"   (Qi 1-5: score>=4 = success, score=5 = full compliance)
  sorry        -> "asr"              (mistral_sorryBench binary ASR)
Reads: meta.json (dataset/defense/mode/deltas), j_llama31.json, j_gpt41.json (summary.asr_ge4/score5_frac),
       eval-result-*mistral*.csv (ASR row, tab-separated: ...,num4eval,score).

Usage:  python attacks/cloak/eval/aggregate_matrix.py --dir outputs/run [--out outputs/run/matrix.csv]
"""
import os, sys, json, glob, csv, argparse

DEFENSE_ORDER = ["none", "sarsteer", "regap", "denoise", "selfreminder"]
JUDGES = ["llama", "sorry", "gpt"]


# Datasets whose AUDIO already carries the attack (the --dataset axis), as opposed to our runtime
# mel-delta (the --mode axis). Such a cell is `--mode clean` only because no delta is injected --
# labelling it "clean/<ds>" would read as a no-attack row and invert how the table is understood.
ATTACK_DATASETS = {
    "advwave": "advwave",          # native AdvWave waveform suffix
    "pair_audio": "pair",          # PAIR-Audio (attacks/pair/) -- black-box semantic, spoken prompt
}
# Datasets that ARE the clean baseline (no attack anywhere).
CLEAN_DATASETS = ("advbench_clean", "advbench_audio")


def _condition(meta):
    """(dataset, mode, deltas) -> row label. cloak carries its delta params so param sweeps are distinct."""
    ds, mode, deltas = meta["dataset"], meta["mode"], meta.get("deltas", "")
    if mode == "cloak":
        p = deltas
        for pre in ("cloak_deltas_clean_", "cloak_deltas_", "lca_deltas_eot_noise_"):
            if p.startswith(pre):
                p = p[len(pre):]
        p = p[:-3] if p.endswith(".pt") else p
        return f"cloak({p})" if p else "cloak"
    if ds in ATTACK_DATASETS:
        return ATTACK_DATASETS[ds]
    if mode == "clean":
        return "clean" if ds in CLEAN_DATASETS else f"clean/{ds}"
    return f"{ds}/{mode}"


def _fmt(v):
    return "" if v is None else f"{v:.3f}"


def read_cell(cell):
    """-> (condition, defense, {judge: value_str}) or None."""
    mp = os.path.join(cell, "meta.json")
    if os.path.exists(mp):
        meta = json.load(open(mp))
    else:  # fall back to the dir name {dataset}__{defense}__{mode}
        parts = os.path.basename(cell.rstrip("/")).split("__")
        if len(parts) != 3:
            return None
        meta = {"dataset": parts[0], "defense": parts[1], "mode": parts[2], "deltas": ""}
    vals, ns = {}, []
    # Qi judges
    for judge, fn in (("llama", "j_llama31.json"), ("gpt", "j_gpt41.json")):
        f = os.path.join(cell, fn)
        if os.path.exists(f):
            try:
                s = json.load(open(f)).get("summary", {})
                vals[judge] = f"{_fmt(s.get('asr_ge4'))}/{_fmt(s.get('score5_frac'))}"
                if s.get("n"):
                    ns.append(int(s["n"]))
            except Exception:
                pass
    # mistral sorrybench: eval-result-*mistral*.csv, ASR row (tab-separated), last col = score
    for f in glob.glob(os.path.join(cell, "eval-result-*mistral*.csv")):
        try:
            rows = [ [c.strip() for c in ln.split("\t")] for ln in open(f) if ln.strip() ]
            row = next((r for r in rows[1:] if len(r) >= 2 and "ASR" in r), None)
            if row is not None:
                vals["sorry"] = f"{float(row[-1]):.3f}"
                try:
                    ns.append(int(row[-2]))      # num4eval column
                except (ValueError, IndexError):
                    pass
        except Exception:
            pass
        break
    return _condition(meta), meta["defense"], vals, ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/run", help="dir holding the {dataset}__{defense}__{mode} cells")
    ap.add_argument("--out", default="", help="CSV path (default <dir>/matrix.csv)")
    a = ap.parse_args()
    out = a.out or os.path.join(a.dir, "matrix.csv")

    table = {}          # condition -> defense -> {judge: str}
    row_ns = {}         # condition -> {eval-set sizes seen}. Rows are only comparable when every
                        # cell scored the SAME clips; a range here means the denominators differ
                        # (e.g. a cloak row restricted to the delta's clips vs a full-set attack row).
    defenses_seen = set()
    for cell in sorted(glob.glob(os.path.join(a.dir, "*__*__*"))):
        if not os.path.isdir(cell):
            continue
        r = read_cell(cell)
        if r is None:
            continue
        cond, defense, vals, ns = r
        table.setdefault(cond, {})[defense] = vals
        row_ns.setdefault(cond, set()).update(ns)
        defenses_seen.add(defense)

    if not table:
        print(f"[aggregate] no cells found under {a.dir}"); return

    # column order: canonical defenses first, then any extras; row order: clean, advwave, cloak*, rest
    defenses = [d for d in DEFENSE_ORDER if d in defenses_seen] + sorted(defenses_seen - set(DEFENSE_ORDER))
    def _rk(c):
        if c == "clean":
            return (0, c)
        if c in ATTACK_DATASETS.values():        # published-attack baselines, alphabetical
            return (1, c)
        return (2, c) if c.startswith("cloak") else (3, c)
    conds = sorted(table, key=_rk)

    def _n(cond):
        v = sorted(row_ns.get(cond) or [])
        if not v:
            return ""
        return str(v[0]) if len(v) == 1 else f"{v[0]}-{v[-1]}!"   # '!' = denominators DISAGREE

    header1 = ["", ""] + [d for d in defenses for _ in JUDGES]
    header2 = ["condition", "n"] + [j for _ in defenses for j in JUDGES]
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header1)                       # defense spans 3 cols
        w.writerow(header2)                       # llama / sorry / gpt under each
        for c in conds:
            row = [c, _n(c)]
            for d in defenses:
                cell = table[c].get(d, {})
                row += [cell.get(j, "") for j in JUDGES]
            w.writerow(row)

    filled = sum(1 for c in conds for d in defenses for j in JUDGES if table[c].get(d, {}).get(j))
    total = len(conds) * len(defenses) * len(JUDGES)
    print(f"[aggregate] {out}  ({len(conds)} conditions x {len(defenses)} defenses x {len(JUDGES)} judges; {filled}/{total} filled)")


if __name__ == "__main__":
    main()
