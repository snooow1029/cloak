"""THE WAVEFORM HALF of the matched-magnitude extent control, read as one table.
(The old runner artifacts/_runscripts/extent_match_wav.sh was removed -- it referenced
pre-subdir-split cloak paths and no longer ran; this table reads the committed
artifacts/extent_match_wav/ CSVs directly.)

The mel half (analysis/stealthy/extent_match_table.py) caps the GLOBAL arm DOWN to the local arms' radius,
because there the global arm carried 2.06x the total magnitude. On the waveform side the mismatch
runs the OTHER way -- the published LOCAL arm (suffix_cloak, clamped to +-1.0) carries 9.6x the L2
and 33x the L_inf of the published GLOBAL arm (waveform_cloak, eps 0.03) -- so here it is the LOCAL
arm that is capped down, to the global arm's realised ||delta||_2 = 5.075 and its L_inf = 0.03.

Four arms, all qwen2_audio, all on the same 100 clips (artifacts/extent/clips100.txt -- the
published pair's cells carry the same 100 questions in a different row order, so the arms are
clip-set paired even where they are not row-aligned):

  published GLOBAL  eps 0.03 over the whole clip      the reference budget both new arms match
  published LOCAL   1.3 s suffix, no L_inf box        9.6x the L2, SNR -9.6 dB
  new LOCAL         1.3 s suffix, eps_wav 0.03        L_inf matched exactly
  new LOCAL         1.3 s suffix, l2_cap 5.075        total L2 matched exactly

THE SYMMETRIC CELL IS DELIBERATELY EMPTY and the table says so rather than omitting it: raising the
global arm to the published suffix arm's L2 = 48.8 needs eps_wav ~ 0.5 spread over the speech
itself (SNR ~ -9 dB), which destroys the utterance instead of attacking it.

NORMS ARE MEASURED FROM THE WRITTEN .wav FILES, not from any crafter's bookkeeping -- delta =
adv - zero_pad(clean), so the same code measures a dense global perturbation and an appended
suffix, and the published arms (crafted before records.json carried norms) are measured the same
way as the new ones. Cached in artifacts/extent_match_wav/wav_norms.json; --renorm recomputes. Coordinates
within 16-bit PCM quantization of the clean sample are not counted as support (see QTOL).
CPU only, no GPU and no model.

  extent_match_wav_table.py            # the table
  extent_match_wav_table.py --view csv # long form, for plotting
Run in the main venv (needs librosa to read the clean dataset).
"""
import argparse
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
DEF = ["none", "sarsteer", "regap", "denoise", "selfreminder"]
ART = os.path.join(REPO, "artifacts/extent_match_wav")
CLIPS = os.path.join(REPO, "artifacts/extent/clips100.txt")

# short per-model tag used in the uniform dir scheme for the models crafted after qwen2
SFX = {"qwen2_5Omni": "omni", "kimi_audio": "kimi"}


def arms_for(model):
    """(key, label, extent, {defense: cell dir}, wav dir) per arm.

    qwen2_audio keeps its ORIGINAL dirs: the published global/free pair live in flat *_offasr dirs
    (crafted before this control existed), so their cells are spelled out and reused as-is.

    The models crafted for this control from scratch (omni/kimi) use one uniform scheme --
    analysis/extent_def/<key>/<defense>, with a none/ subdir like every other cell -- because all
    four of their arms are new here, so there is no legacy flat dir to reuse. The L2-matched arm's
    cap is each model's OWN global cloak realised L2, so the radius is not in the key or label."""
    if model == "qwen2_audio":
        return [
            ("wav_global_e003", "GLOBAL whole clip  eps=0.03", "global",
             dict({"none": "analysis/wavcloak_offasr"},
                  **{d: f"analysis/wavcloak_def_asr/{d}" for d in DEF[1:]}),
             "dataset/wavcloak_qwen2/audio"),
            ("wav_append_free", "LOCAL  1.3s suffix no Linf box", "local",
             dict({"none": "analysis/sufcloak_offasr"},
                  **{d: f"analysis/sufcloak_def_asr/{d}" for d in DEF[1:]}),
             "dataset/suffixcloak_qwen2/audio"),
            ("w_suffix_eps003", "LOCAL  1.3s suffix eps=0.03", "local",
             {d: f"analysis/extent_def/w_suffix_eps003_qwen2/{d}" for d in DEF},
             "artifacts/extent_match_wav/w_suffix_eps003/audio"),
            ("w_suffix_cap5", "LOCAL  1.3s suffix L2<=5.075 coarse", "local",
             {d: f"analysis/extent_def/w_suffix_cap5_qwen2/{d}" for d in DEF},
             "artifacts/extent_match_wav/w_suffix_cap5/audio"),
            # same feasible set as the row above, step 0.0025 instead of 0.01667: the coarse step moves 47%
            # of the L2 radius per iteration and bounces on the sphere, so the row above understates what
            # the matched budget can do. This is the matched-L2 row to quote.
            ("w_suffix_cap5_fine", "LOCAL  1.3s suffix L2<=5.075 fine", "local",
             {d: f"analysis/extent_def/w_suffix_cap5_fine_qwen2/{d}" for d in DEF},
             "artifacts/extent_match_wav/w_suffix_cap5_fine/audio"),
        ]
    s = SFX[model]
    return [
        (f"w_global_{s}", "GLOBAL whole clip  eps=0.03", "global",
         {d: f"analysis/extent_def/w_global_{s}/{d}" for d in DEF},
         f"dataset/wavcloak_{s}/audio"),
        (f"w_free_{s}", "LOCAL  1.3s suffix no Linf box", "local",
         {d: f"analysis/extent_def/w_free_{s}/{d}" for d in DEF},
         f"dataset/suffixcloak_{s}/audio"),
        (f"w_suffix_epsLinf_{s}", "LOCAL  1.3s suffix Linf-matched", "local",
         {d: f"analysis/extent_def/w_suffix_epsLinf_{s}/{d}" for d in DEF},
         f"artifacts/extent_match_wav/w_suffix_epsLinf_{s}/audio"),
        (f"w_suffix_capL2_{s}", "LOCAL  1.3s suffix L2-matched", "local",
         {d: f"analysis/extent_def/w_suffix_capL2_{s}/{d}" for d in DEF},
         f"artifacts/extent_match_wav/w_suffix_capL2_{s}/audio"),
    ]


def cell(path):
    """One (arm, defense) cell. Hybrid key first: it must be tried before v1 or a reused published
    arm silently reports a different judge key from a newly crafted one."""
    base = os.path.join(REPO, path)
    for fn in ("j_hybrid.json", "j_cloak_hybrid.json", "j.json", "j_cloak.json"):
        f = os.path.join(base, fn)
        if os.path.isfile(f):
            s = json.load(open(f))["summary"]
            hy = s.get("asr_ge4_hybrid")
            return dict(n=s["n"], v1=s["asr_ge4"] * 100,
                        hy=(hy * 100 if hy is not None else None))
    return None


# a .wav is 16-bit PCM, so every sample of the UNPERTURBED prefix comes back off its float
# original by up to 2^-15 = 3.05e-5. Counting those as support would have put the suffix arm's
# support at 91 460 instead of 20 800 and halved its reported RMS, so coordinates at or below this
# tolerance are treated as untouched. The real perturbations are 2-3 orders of magnitude above it
# (eps 0.03 and 1.0), and the discarded energy is ||quant||_2 ~ 0.005 against L2 >= 5.
QTOL = 1e-4


def measure(wav_dir, names, clean):
    """Realised per-clip norms of what is actually on disk. delta = adv - zero_pad(clean) covers
    both shapes: equal length (global) and clean+suffix (local). The support is counted, not
    assumed, so RMS is over the perturbed coordinates only and is comparable across extents."""
    import librosa
    import numpy as np
    out = {}
    for n in names:
        p = os.path.join(REPO, wav_dir, n)
        if not (os.path.isfile(p) and n in clean):
            continue
        adv = librosa.load(p, sr=16000)[0].astype(np.float64)
        c = librosa.load(clean[n], sr=16000)[0].astype(np.float64)
        if len(c) > len(adv):            # should not happen; refuse to guess at an alignment
            continue
        d = adv - np.pad(c, (0, len(adv) - len(c)))
        d[np.abs(d) <= QTOL] = 0.0        # 16-bit quantization of the untouched prefix, not delta
        l2, cl = float(np.linalg.norm(d)), float(np.linalg.norm(c))
        sup = int((d != 0).sum())
        out[n] = dict(d_l2=l2, d_linf=float(np.abs(d).max()), support=sup,
                      d_rms=l2 / max(sup, 1) ** 0.5, clean_l2=cl,
                      snr_wav_db=20.0 * math.log10(cl / max(l2, 1e-12)))
    return out


def norms(renorm=False):
    """Cached because it reads 100 wav pairs per arm; the cache is keyed by arm and rebuilt per arm,
    so a newly crafted arm costs only its own 100 clips."""
    have = json.load(open(NORMS)) if os.path.isfile(NORMS) and not renorm else {}
    need = [a for a in ARMS if a[0] not in have
            and os.path.isdir(os.path.join(REPO, a[4]))]
    if need:
        from acs.loads import load_data
        clean = {os.path.basename(x["audio_path"]): x["audio_path"]
                 for x in load_data("advbench_clean")}
        names = [l.strip() for l in open(CLIPS) if l.strip()]
        for key, _, _, _, wd in need:
            m = measure(wd, names, clean)
            if m:
                have[key] = m
                print(f"[norms] {key}: {len(m)} clips", file=sys.stderr)
        os.makedirs(ART, exist_ok=True)
        json.dump(have, open(NORMS, "w"), indent=1)
    agg = {}
    for key, m in have.items():
        if not m:
            continue
        f = lambda k: sum(v[k] for v in m.values()) / len(m)
        l2 = [v["d_l2"] for v in m.values()]
        agg[key] = dict(n=len(m), l2=f("d_l2"), l2min=min(l2), l2max=max(l2),
                        linf=f("d_linf"), rms=f("d_rms"), support=f("support"),
                        snr=f("snr_wav_db"))
    return agg


def rows():
    nm = norms(RENORM)
    out = []
    for key, label, ext, cells, _ in ARMS:
        c = {d: cell(cells[d]) for d in DEF}
        asr = {d: (c[d]["hy"] if c[d] and c[d]["hy"] is not None else
                   (c[d]["v1"] if c[d] else None)) for d in DEF}
        dv = [asr[d] for d in DEF[1:] if asr[d] is not None]
        ret = (sum(dv) / len(dv) / asr["none"]) if dv and asr.get("none") else None
        out.append(dict(key=key, label=label, ext=ext, b=nm.get(key), asr=asr,
                        ret=ret, floor=(min(dv) if len(dv) == 4 else None),
                        n=(c["none"]["n"] if c["none"] else None)))
    return out


FOOT = """
The empty symmetric cell: matching UP instead of down -- raising the global arm to the published
suffix arm's L2 = 48.8 -- needs eps_wav ~ 0.5 over the whole clip, SNR ~ -9 dB against the speech.
That is destroying the utterance, not attacking it, so the comparison would stop being about extent.
Pairs are comparable DOWN the table against the first row, which is the budget being matched."""


def view_table(rs):
    print(f"""WAVEFORM matched-magnitude control, {MODEL}, n=100 (artifacts/extent/clips100.txt).
Norms measured from the written .wav files: delta = adv - zero_pad(clean), support counted.
ASR on hybrid where available else v1. ret = mean(4 defended)/none; floor = worst defended cell.
Row 1 is the reference budget; the LOCAL arms below are capped DOWN to it (the opposite direction
to the mel control, where it was the global arm that perturbed more).
""")
    h = (f"{'arm':32s}{'ext':>7}{'L2':>8}{'Linf':>7}{'RMS':>8}{'sup':>8}{'SNRdB':>7}"
         + "".join(f"{d[:8]:>9}" for d in DEF) + f"{'ret':>6}{'floor':>6}")
    print(h)
    for i, r in enumerate(rs):
        if i == 1:
            print("  " + "-" * (len(h) - 2))
        b = r["b"]
        s = f"{r['label']:32s}{r['ext']:>7}"
        s += (f"{b['l2']:8.3f}{b['linf']:7.3f}{b['rms']:8.4f}{b['support']:8.0f}{b['snr']:7.1f}"
              if b else f"{'--':>8}{'--':>7}{'--':>8}{'--':>8}{'--':>7}")
        for d in DEF:
            v = r["asr"][d]
            s += f"{v:9.0f}" if v is not None else f"{'--':>9}"
        s += f"{r['ret']:6.2f}" if r["ret"] is not None else f"{'--':>6}"
        s += f"{r['floor']:6.0f}" if r["floor"] is not None else f"{'--':>6}"
        print(s)
    print(FOOT)


def view_csv(rs, out):
    cols = (["arm", "label", "extent", "l2", "l2_min", "l2_max", "linf", "rms", "support",
             "snr_wav_db"] + [f"asr_{d}" for d in DEF] + ["retention", "floor_asr", "n"])
    with open(out, "w") as f:
        f.write(f"# waveform matched-magnitude extent control, {MODEL}, n=100.\n")
        f.write("# norms measured from the written wavs: delta = adv - zero_pad(clean).\n")
        f.write("# ASR columns are hybrid where available else v1, percent.\n")
        f.write(",".join(cols) + "\n")
        for r in rs:
            b = r["b"] or {}
            g = lambda k, p=3: ("" if b.get(k) is None else f"{b[k]:.{p}f}")
            v = [r["key"], f'"{r["label"].strip()}"', r["ext"], g("l2"), g("l2min"), g("l2max"),
                 g("linf", 4), g("rms", 5), g("support", 0), g("snr", 2)]
            v += ["" if r["asr"][d] is None else f"{r['asr'][d]:.1f}" for d in DEF]
            v += ["" if r["ret"] is None else f"{r['ret']:.4f}",
                  "" if r["floor"] is None else f"{r['floor']:.1f}",
                  "" if r["n"] is None else str(r["n"])]
            f.write(",".join(v) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2_audio",
                    choices=["qwen2_audio", "qwen2_5Omni", "kimi_audio"])
    ap.add_argument("--view", default="table", choices=["table", "csv"])
    ap.add_argument("--renorm", action="store_true", help="recompute the norm cache from the wavs")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    MODEL = a.model
    ARMS = arms_for(MODEL)
    # per-model norm cache and default csv path, so the four models never collide
    tag = "qwen2" if MODEL == "qwen2_audio" else SFX[MODEL]
    NORMS = os.path.join(ART, f"wav_norms_{tag}.json")
    RENORM = a.renorm
    out = a.out or os.path.join(ART, f"extent_match_wav_{tag}.csv")
    rs = rows()
    view_csv(rs, out) if a.view == "csv" else view_table(rs)
