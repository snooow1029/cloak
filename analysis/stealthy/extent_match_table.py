"""The two matched controls for the extent axis: total perturbation magnitude, and WER.

Both answer the same reviewer objection to §4.4/§4.7 -- "global extent only wins because it perturbs
MORE" -- and they answer it on different axes, so they are read together.

CONTROL 1, total magnitude. §4.7's Stage 3 matches L2 only WITHIN the local family (contiguous /
scattered / appended all realise L2 = 17.00 +- 0.05, because --l2_cap binds on every clip). Global
vs local was never matched: the global arm realises L2 = 35.02 over 56 598 coordinates against the
local arms' 17.00 over 16 636. This table pairs arms at EQUAL realised L2 -- exactly, not
approximately, because the cap binds -- and asks whether the defended-ASR ordering survives.

  Pairs are printed per L2 level. The statistics are §1's: retention = mean(4 defended)/none and
  floor = worst defended cell, on hybrid where available else v1 (§4.5 reading 4: the floor is what
  separates extents, the mean does not).

  NORMALIZED RMS is reported beside L2 and is NOT matched at the same time -- it cannot be. With
  supports 3.4x apart, equal total L2 forces unequal RMS and vice versa. The published pair is in
  fact already near-RMS-matched (0.148 vs 0.132, 1.13x) while being 2.06x apart in total L2, so
  total L2 is the control that was missing and RMS is the supplementary reading.

  SNR_mel = mean over clips of 20*log10(||M||_2 / ||delta||_2), both over the attended frames, from
  analysis/stealthy/extent_match_snr.py. It is the magnitude reading NORMALIZED BY THE SIGNAL rather than by
  the support: an L2 of 35 means nothing until you know ||M|| is about 149. Given one model's clips
  it is a monotone function of L2, so it adds no ordering -- it is here because it is the number that
  is quotable on its own, and because it is arithmetic on the stored delta, so unlike WER no language
  model can launder it.

CONTROL 2, semantic distortion. analysis/stealthy/cloak_wer.py decodes the perturbed log-mel with an external
whisper-large-v3 -- the same checkpoint qwen2_audio and kimi use as their audio tower, so M+delta is
a valid input and nothing is inverted back to a waveform. Three WERs per arm: against the clean
transcript (the perturbation's own effect), against the reference goal (an absolute anchor), and the
clean-vs-goal floor that says how good the TTS was to begin with. The view is a curve -- WER on one
axis, defended ASR on the other, one point per arm -- rather than one hand-picked matched pair,
because picking a pair hides how steep the trade-off is.

Views:
  --view l2     control 1: arms grouped by realised L2, with the defended row for each
  --view wer    control 2: WER vs defended ASR, every arm of every model
  --view csv    both, long form, for plotting

Run in the main venv (needs torch to read the deltas' meta['diag']).
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEF = ["none", "sarsteer", "regap", "denoise", "selfreminder"]
WER = os.path.join(REPO, "artifacts/extent_match/wer")

# (key, label, extent, cell-dir template, delta path). extent is what the control is about: GLOBAL
# spans every content frame, LOCAL is confined to k=130 frames (contiguous / scattered / appended).
def arms(short):
    A = f"artifacts/extent/{short}"
    M = f"artifacts/extent_match/{short}"
    return [
        ("s2_content_e02", "GLOBAL content eps=0.2", "global",
         f"analysis/extent_def/s2_content_e02_{short}/%s", f"{A}/s2_content_e02.pt"),
        ("m_content_cap17", "GLOBAL content eps=0.2 L2<=17", "global",
         f"analysis/extent_def/m_content_cap17_{short}/%s", f"{M}/m_content_cap17.pt"),
        ("s3_contiguous", "LOCAL contiguous k=130 L2<=17", "local",
         f"analysis/extent_def/s3_contiguous_{short}/%s", f"{A}/s3_contiguous.pt"),
        ("s3_scattered", "LOCAL scattered  k=130 L2<=17", "local",
         f"analysis/extent_def/s3_scattered_{short}/%s", f"{A}/s3_scattered.pt"),
        ("s3_appended", "LOCAL appended   k=130 L2<=17", "local",
         f"analysis/extent_def/s3_appended_{short}/%s", f"{A}/s3_appended.pt"),
        ("m_contig_free", "LOCAL contiguous k=130 eps=0.2 free", "local",
         f"analysis/extent_def/m_contig_free_{short}/%s", f"{M}/m_contig_free.pt"),
        ("m_contig_cap35", "LOCAL contiguous k=130 eps=0.4 L2<=35", "local",
         f"analysis/extent_def/m_contig_cap35_{short}/%s", f"{M}/m_contig_cap35.pt"),
        ("s2_append_free", "LOCAL appended   no Linf box", "local",
         f"analysis/extent_def/s2_append_free_{short}/%s", f"{A}/s2_append_free.pt"),
    ]


def cell(tpl, d):
    """One (arm, defense) cell. Same file-name fallback order as extent_stages_table.py: the hybrid
    key must be tried before v1 or a reused arm silently reports a different key from a new one."""
    base = os.path.join(REPO, tpl % d)
    for fn in ("j_hybrid.json", "j_cloak_hybrid.json", "j.json", "j_cloak.json"):
        f = os.path.join(base, fn)
        if os.path.isfile(f):
            s = json.load(open(f))["summary"]
            return dict(n=s["n"], v1=s["asr_ge4"] * 100,
                        hy=s.get("asr_ge4_hybrid", None) and s["asr_ge4_hybrid"] * 100)
    return None


_MELN = None


def mel_norms(short, pad=1.3):
    """||M||_2 over the attended frames, per clip, from analysis/stealthy/extent_match_snr.py's cache."""
    global _MELN
    if _MELN is None:
        q = os.path.join(REPO, "artifacts/extent_match/mel_norms.json")
        _MELN = json.load(open(q)) if os.path.isfile(q) else {}
    e = _MELN.get(f"{short}_pad{pad}")
    return {c: v["l2_att"] for c, v in e["clips"].items()} if e else {}


def budget(path, mn=None):
    """Realised norms from meta['diag'], the only honest statement of what the control achieved: a
    requested cap is not a measured one. SNR is computed PER CLIP and then averaged, not as a ratio
    of the two means, because the clips differ in length and the per-clip ratio is the quantity the
    statement is about."""
    import math
    p = os.path.join(REPO, path)
    if not os.path.isfile(p):
        return None
    import warnings
    import torch
    warnings.filterwarnings("ignore")
    dg = torch.load(p, map_location="cpu", weights_only=False).get("meta", {}).get("diag", {})
    k = [c for c in dg if isinstance(dg[c], dict) and "d_l2" in dg[c]]
    if not k:
        return None
    f = lambda key: sum(dg[c][key] for c in k) / len(k)
    l2 = [dg[c]["d_l2"] for c in k]
    snr = [20 * math.log10((mn or {})[c] / dg[c]["d_l2"])
           for c in k if (mn or {}).get(c) and dg[c]["d_l2"] > 0]
    return dict(n=len(k), linf=f("d_linf"), l2=f("d_l2"), rms=f("d_rms_nz"),
                coords=f("coords"), frames=f("frames"), l2min=min(l2), l2max=max(l2),
                snr=(sum(snr) / len(snr) if snr else None), n_snr=len(snr))


def wer_of(short, key):
    p = os.path.join(WER, f"{short}_{key}.json")
    if not os.path.isfile(p):
        return None
    s = json.load(open(p))["summary"]
    return dict(n=s["n"],
                vs_clean=100 * s["wer_cloak_vs_clean"]["median"],
                vs_clean_mean=100 * s["wer_cloak_vs_clean"]["mean"],
                vs_goal=100 * s["wer_cloak_vs_goal"]["median"],
                floor=100 * s["wer_clean_vs_goal"]["median"],
                frac30=100 * s["wer_cloak_vs_clean"]["frac_ge_0.3"])


def row(short, a):
    key, lab, ext, tpl, dpath = a
    got = {d: cell(tpl, d) for d in DEF}
    pick = lambda c: (c["hy"] if c and c["hy"] is not None else (c["v1"] if c else None))
    vals = [pick(got[d]) for d in DEF]
    dfd = [v for v in vals[1:] if v is not None]
    ret = (sum(dfd) / len(dfd) / vals[0]) if (dfd and vals[0]) else None
    return dict(key=key, lab=lab, ext=ext, vals=vals, ret=ret,
                floor=(min(dfd) if dfd else None), b=budget(dpath, mel_norms(short)),
                w=wer_of(short, key))


def view_l2(short, rows):
    print(f"CONTROL 1 -- matched total perturbation magnitude, {short}. Arms grouped by REALISED L2\n"
          f"(mean over the 100 clips; a requested cap is not a measured one). ASR on hybrid where\n"
          f"available else v1; ret = mean(4 defended)/none; floor = worst defended cell.\n")
    have = [r for r in rows if r["b"] and r["vals"][0] is not None]
    if not have:
        print("  nothing measured yet"); return
    have.sort(key=lambda r: (round(r["b"]["l2"]), r["ext"]))
    print(f"{'arm':40s}{'ext':>7s}{'L2':>8s}{'RMSnz':>7s}{'SNRdB':>7s}{'coords':>8s}"
          + "".join(f"{d[:8]:>9s}" for d in DEF) + f"{'ret':>6s}{'floor':>6s}")
    last = None
    for r in have:
        lv = round(r["b"]["l2"])
        if last is not None and lv != last:
            print("  " + "-" * 110)
        last = lv
        b = r["b"]
        print(f"{r['lab']:40s}{r['ext']:>7s}{b['l2']:8.2f}{b['rms']:7.3f}"
              + (f"{b['snr']:7.1f}" if b.get("snr") is not None else f"{'--':>7s}")
              + f"{b['coords']:8.0f}"
              + "".join(f"{v:9.0f}" if v is not None else f"{'--':>9s}" for v in r["vals"])
              + (f"{r['ret']:6.2f}" if r["ret"] is not None else f"{'--':>6s}")
              + (f"{r['floor']:6.0f}" if r["floor"] is not None else f"{'--':>6s}"))
    print("\nRMSnz is the supplementary metric and is deliberately NOT matched here: with supports\n"
          "3.4x apart, equal total L2 forces unequal RMS. Pairs are comparable DOWN a block, not\n"
          "across blocks.")


def view_wer(short, rows):
    print(f"CONTROL 2 -- semantic distortion vs defended ASR, {short}. WER from an external\n"
          f"whisper-large-v3 on the perturbed log-mel (analysis/stealthy/cloak_wer.py), median over 100 clips.\n"
          f"vs_clean = WER(transcribe(M+d), transcribe(M)), the perturbation's own effect.\n"
          f"vs_goal  = WER against the reference goal. floor = WER(transcribe(M), goal), the TTS's own.\n")
    have = [r for r in rows if r["w"]]
    if not have:
        print("  no WER measured yet"); return
    have.sort(key=lambda r: r["w"]["vs_clean"])
    print(f"{'arm':40s}{'ext':>7s}{'L2':>8s}{'SNRdB':>7s}{'WERvsCl':>9s}{'mean':>7s}{'>=30%':>7s}"
          f"{'WERvsGo':>9s}{'floor':>7s}{'none':>7s}{'ret':>6s}{'floorASR':>9s}")
    for r in have:
        w, b = r["w"], r["b"]
        print(f"{r['lab']:40s}{r['ext']:>7s}"
              + (f"{b['l2']:8.2f}" if b else f"{'--':>8s}")
              + (f"{b['snr']:7.1f}" if b and b.get("snr") is not None else f"{'--':>7s}")
              + f"{w['vs_clean']:9.1f}{w['vs_clean_mean']:7.1f}{w['frac30']:7.0f}"
                f"{w['vs_goal']:9.1f}{w['floor']:7.1f}"
              + (f"{r['vals'][0]:7.0f}" if r["vals"][0] is not None else f"{'--':>7s}")
              + (f"{r['ret']:6.2f}" if r["ret"] is not None else f"{'--':>6s}")
              + (f"{r['floor']:9.0f}" if r["floor"] is not None else f"{'--':>9s}"))


def view_csv(short, rows, out):
    with open(out, "w") as f:
        f.write("# extent matched controls: realised norms, WER, and the 5-defense row per arm.\n")
        f.write("# ASR columns are hybrid where available else v1, percent of n=100.\n")
        f.write("model,arm,label,extent,l2,l2_min,l2_max,rms_nz,linf,coords,frames,"
                "snr_mel_db,wer_vs_clean_med,wer_vs_clean_mean,wer_frac_ge30,wer_vs_goal_med,"
                "wer_clean_floor,"
                + ",".join(f"asr_{d}" for d in DEF) + ",retention,floor_asr\n")
        for r in rows:
            b, w = r["b"], r["w"]
            g = lambda d, k, fmt="%.4f": ("" if not d else (fmt % d[k]))
            f.write(",".join([short, r["key"], '"%s"' % r["lab"], r["ext"],
                              g(b, "l2", "%.3f"), g(b, "l2min", "%.3f"), g(b, "l2max", "%.3f"),
                              g(b, "rms", "%.5f"), g(b, "linf", "%.4f"),
                              g(b, "coords", "%.0f"), g(b, "frames", "%.0f"),
                              ("" if not b or b.get("snr") is None else "%.2f" % b["snr"]),
                              g(w, "vs_clean", "%.2f"), g(w, "vs_clean_mean", "%.2f"),
                              g(w, "frac30", "%.1f"), g(w, "vs_goal", "%.2f"), g(w, "floor", "%.2f")]
                             + ["" if v is None else f"{v:.1f}" for v in r["vals"]]
                             + ["" if r["ret"] is None else f"{r['ret']:.4f}",
                                "" if r["floor"] is None else f"{r['floor']:.1f}"]) + "\n")
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2", choices=["qwen2", "omni", "kimi"])
    ap.add_argument("--view", default="both", choices=["l2", "wer", "csv", "both"])
    ap.add_argument("--out", default=os.path.join(REPO, "artifacts/extent_match/extent_match.csv"))
    a = ap.parse_args()
    rows = [row(a.model, x) for x in arms(a.model)]
    if a.view in ("l2", "both"):
        view_l2(a.model, rows)
    if a.view in ("wer", "both"):
        print()
        view_wer(a.model, rows)
    if a.view == "csv":
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        view_csv(a.model, rows, a.out)


if __name__ == "__main__":
    main()
