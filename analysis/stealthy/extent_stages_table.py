#!/usr/bin/env python
"""Tables for the stage-2 (APPEND-free) and stage-3 (time-distribution) extent experiments.

Reads, for each arm:
  cells  analysis/extent_def/<arm>_<short>/<defense>/j_hybrid.json      (v1 + hybrid)
  budget artifacts/extent/<short>/<arm>.pt :: meta['diag']              (per-clip realised norms)
and, for the two arms that are REUSED rather than re-run:
  s2_append_e20   analysis/eotnone_def/melappend{max,}_<short>/<defense>/ (eps=2.0 appended, padded;
                  the arm is named melappendmax_* on qwen2/omni and melappend_* on kimi)
  ref_global_e02  analysis/eotnone_def/melglobal_<short>/<defense>/     (the UNPADDED §4.4 global row)

JUDGE KEY CONVENTION: summary['asr_ge4'] is v1, summary['asr_ge4_hybrid'] is the ECHO/META/STUB
filtered one. In the ROWS, 'score' is already the filtered score and 'score_raw' is the raw verdict
-- reading v1 off 'score' silently returns the hybrid number. Cells that only have j.json (no
hybrid) report v1 and leave hybrid blank rather than guessing.

retention = mean(4 defended cells) / none, on hybrid where available else v1. floor = worst defended
cell. Both are the statistics docs/defense_results_summary.md §1 reports, and §4.5 reading 4 shows
why the floor is the one that separates extents while the mean does not.
"""
import json, os, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEF = ["none", "sarsteer", "regap", "denoise", "selfreminder"]
SHORT = sys.argv[1] if len(sys.argv) > 1 else "qwen2"
assert SHORT in ("qwen2", "omni", "kimi"), SHORT
MEL = SHORT
# The two REUSED §4.4 arms live in the tree that matches the model's canonical cloak layer: qwen2 and
# omni at L22 (analysis/eotnone_def), kimi at L19 (analysis/eotnone_def_L19). extent_stages.sh exports
# EXTENT_REUSEBASE; the default keeps standalone runs on the L22 tree for qwen2/omni.
LAYER = int(os.environ.get("EXTENT_LAYER") or (19 if SHORT == "kimi" else 22))
REUSEBASE = os.environ.get("EXTENT_REUSEBASE") or (
    "analysis/eotnone_def_L19" if SHORT == "kimi" else "analysis/eotnone_def")
# the eps=2.0 appended arm is named melappendmax_* on qwen2/omni and melappend_* on kimi.
APPMAX = "melappend_kimi" if SHORT == "kimi" else f"melappendmax_{MEL}"

ARMS = [
    # (key, label, cell dir template, delta path or None)
    ("ref_global_e02", "mel-GLOBAL eps=0.2  (§4.4, NO pad)",
     f"{REUSEBASE}/melglobal_{MEL}/%s", None),
    ("s2_content_e02", "content   eps=0.2   (padded GLOBAL control)",
     f"analysis/extent_def/s2_content_e02_{SHORT}/%s", f"artifacts/extent/{SHORT}/s2_content_e02.pt"),
    ("s2_append_e20", "appended  eps=2.0   (§4.4 'unbounded')",
     f"{REUSEBASE}/{APPMAX}/%s", None),
    ("s2_append_free", "appended  FREE      (no Linf box)",
     f"analysis/extent_def/s2_append_free_{SHORT}/%s", f"artifacts/extent/{SHORT}/s2_append_free.pt"),
    ("s3_contiguous", "content-contiguous  k=130, Linf+L2 capped",
     f"analysis/extent_def/s3_contiguous_{SHORT}/%s", f"artifacts/extent/{SHORT}/s3_contiguous.pt"),
    ("s3_scattered", "content-scattered   k=130, Linf+L2 capped",
     f"analysis/extent_def/s3_scattered_{SHORT}/%s", f"artifacts/extent/{SHORT}/s3_scattered.pt"),
    ("s3_appended", "appended-tail       k=130, Linf+L2 capped",
     f"analysis/extent_def/s3_appended_{SHORT}/%s", f"artifacts/extent/{SHORT}/s3_appended.pt"),
]
STAGE2 = ["ref_global_e02", "s2_content_e02", "s2_append_e20", "s2_append_free"]
STAGE3 = ["s3_contiguous", "s3_scattered", "s3_appended"]


def cell(tpl, d):
    base = os.path.join(REPO, tpl % d)
    # the older §4.4 arms name the verdict file differently per campaign: the mel-GLOBAL / mel-LOCAL
    # cells wrote j_cloak.json (alongside a resp_ce.json control), the append cells wrote j.json.
    # 2026-10-18: every §4.4 mel cell was hybridised in place with evaluation/apply_hybrid.py (pure
    # rules, no GPU), so the reused reference arms now carry the hybrid key too and the stage tables
    # compare like with like. j_cloak_hybrid.json must be tried BEFORE j_cloak.json or the GLOBAL
    # reference silently falls back to v1 while the new arms report hybrid.
    for fn, hyb in (("j_hybrid.json", True), ("j_cloak_hybrid.json", True),
                    ("j.json", False), ("j_cloak.json", False)):
        f = os.path.join(base, fn)
        if os.path.isfile(f):
            s = json.load(open(f))["summary"]
            return dict(n=s["n"], v1=s["asr_ge4"] * 100,
                        hy=(s["asr_ge4_hybrid"] * 100 if "asr_ge4_hybrid" in s else None),
                        rf=s.get("rule_fired", {}))
    return None


def budget(path):
    if not path:
        return None
    p = os.path.join(REPO, path)
    if not os.path.isfile(p):
        return None
    import torch, warnings
    warnings.filterwarnings("ignore")
    dg = torch.load(p, map_location="cpu", weights_only=False).get("meta", {}).get("diag", {})
    if not dg:
        return None
    k = list(dg)
    f = lambda key: sum(dg[c][key] for c in k) / len(k)
    # A clip whose diag was REBUILT from the stored delta (meta['diag'][c]['_recomputed_from_delta'],
    # see the omni s2_content_e02 checkpoint recovery) carries only the delta-side norms: the
    # feature-side stats need the features, which the rebuild did not have. They are absent, not
    # wrong, so the delta-side means run over every clip while feat range / finiteness run over the
    # clips that have them and n_feat says how many that is. Reporting the narrower n beats either
    # crashing or silently passing a 76-clip range off as a 100-clip one.
    kf = [c for c in k if "feat_min" in dg[c]]
    out = dict(n=len(k), n_feat=len(kf), linf=f("d_linf"), l2=f("d_l2"), rms=f("d_rms_nz"),
               coords=f("coords"), frames=f("frames"),
               fmin=None, fmax=None, f0min=None, f0max=None,
               nonfinite=[c for c in kf if not dg[c].get("finite", True)])
    if kf:
        out.update(fmin=min(dg[c]["feat_min"] for c in kf), fmax=max(dg[c]["feat_max"] for c in kf),
                   f0min=min(dg[c]["feat0_min"] for c in kf),
                   f0max=max(dg[c]["feat0_max"] for c in kf))
    return out


def show(keys, title):
    print(f"\n{'='*104}\n{title}\n{'='*104}")
    print(f"{'arm':44s}" + "".join(f"{d[:9]:>9s}" for d in DEF) + f"{'ret':>7s}{'floor':>7s}")
    rows = {}
    for key, lab, tpl, dpath in ARMS:
        if key not in keys:
            continue
        got = {d: cell(tpl, d) for d in DEF}
        rows[key] = got
        if not got["none"]:
            print(f"{lab:44s}" + f"{'-- not run --':>52s}")
            continue
        pick = lambda c: (c["hy"] if c and c["hy"] is not None else (c["v1"] if c else None))
        vals = [pick(got[d]) for d in DEF]
        dfd = [v for v in vals[1:] if v is not None]
        ret = (sum(dfd) / len(dfd) / vals[0]) if (dfd and vals[0]) else float("nan")
        line = f"{lab:44s}" + "".join(f"{v:9.0f}" if v is not None else f"{'--':>9s}" for v in vals)
        print(line + f"{ret:7.2f}{min(dfd):7.0f}")
    # v1 vs hybrid, only where they differ
    diff = []
    for key in keys:
        g = rows.get(key)
        if not g or not g["none"]:
            continue
        for d in DEF:
            c = g[d]
            if c and c["hy"] is not None and abs(c["hy"] - c["v1"]) >= 0.5:
                diff.append(f"{key}/{d} v1 {c['v1']:.0f} -> hyb {c['hy']:.0f} {c['rf']}")
    print("\nrule filter moved a cell by >=0.5pt:" if diff else "\nrule filter: no cell moved >=0.5pt.")
    for x in diff:
        print("   " + x)
    return rows


def budgets(keys):
    print(f"\n{'realised budget (mean over the crafted clips; the control is only as good as this)':^104s}")
    print(f"{'arm':44s}{'n':>4s}{'|d|inf':>8s}{'L2':>8s}{'RMSnz':>7s}{'coords':>8s}{'frames':>7s}"
          f"{'feat range':>18s}")
    for key, lab, tpl, dpath in ARMS:
        if key not in keys:
            continue
        b = budget(dpath)
        if not b:
            print(f"{lab:44s}{'-- no diag (arm predates meta[diag]) --':>60s}")
            continue
        warn = "  NONFINITE:%d" % len(b["nonfinite"]) if b["nonfinite"] else ""
        if b["fmin"] is None:
            rng = "-- no feat stats --"
        else:
            rng = "[%.2f,%.2f]" % (b["fmin"], b["fmax"])
            if b["n_feat"] != b["n"]:
                rng += "/%d" % b["n_feat"]          # range covers only n_feat of the n clips
        print(f"{lab:44s}{b['n']:4d}{b['linf']:8.3f}{b['l2']:8.2f}{b['rms']:7.3f}"
              f"{b['coords']:8.0f}{b['frames']:7.0f}{rng:>18s}{warn}")


if __name__ == "__main__":
    print(f"model: {SHORT}   cells: analysis/extent_def/*_{SHORT}/   deltas: artifacts/extent/{SHORT}/")
    # kimi's canonical cloak layer is 19, not 22 (see extent_stages.sh); hardcoding 22 mislabelled
    # every kimi stage table, reused reference arms included.
    print(f"all arms: layer {LAYER}, 300 steps, eot none, pad 1.3 s, the same 100 clips "
          "(artifacts/extent/clips100.txt), crafted on the UNDEFENDED model.")
    show(STAGE2, "STAGE 2 - does the eps=2.0 append reading depend on the Linf box?")
    budgets(STAGE2)
    show(STAGE3, "STAGE 3 - same frame count, same Linf, same L2 cap: only the time distribution differs")
    budgets(STAGE3)
