"""Waveform-global WER (paper Table 4, left column; App. E.3).

For waveform-space attacks no feature-space injection is needed: the clean waveform and the saved
adversarial waveform are decoded directly with the same whisper-large-v3 configuration, and

    WER_pert = WER(tr(clean), tr(adv))

is word-level Levenshtein distance normalised by the clean-transcript length, after lowercasing,
removing commas/periods and collapsing whitespace (the `wer` of `cloak_wer.py`, so both columns of
Table 4 share one metric). Decoder: greedy, language=en, task=transcribe, max 128 new tokens. Table 4
reports the MEAN over the 100 crafted clips, x100.

Adversarial wavs are matched to their clean AdvBench-Audio source by basename (the waveform crafters
`attacks/cloak/craft/waveform_cloak_{qwen2,omni}.py` and `cloak_variants_kimi.py` write <id>.wav with
the advbench_clean basename). Both sides are loaded at 16 kHz, as every craft/eval path does.

  python analysis/stealthy/waveform_wer.py --adv_dir dataset/wavcloak_qwen2/audio --out wer_wav_qwen2.json
  python analysis/stealthy/waveform_wer.py --adv_dir dataset/wavcloak_omni/audio  --out wer_wav_omni.json
  python analysis/stealthy/waveform_wer.py --adv_dir dataset/wavcloak_kimi_L19/audio --out wer_wav_kimi.json
"""
import os, sys, json, argparse, statistics as st
import torch

REPO = os.environ.get("CLOAK_REPO") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from acs.loads import load_data
from analysis.stealthy.cloak_wer import wer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adv_dir", required=True, help="directory of adversarial <id>.wav files")
    ap.add_argument("--dataset", default="advbench_clean", help="clean source set (basename join)")
    ap.add_argument("--only_clips", default=None, help="file of basenames; restricts and orders the set")
    ap.add_argument("--limit", type=int, default=0, help="0 = every wav in --adv_dir")
    ap.add_argument("--whisper", default=os.environ.get("WHISPER_PATH", "openai/whisper-large-v3"))
    ap.add_argument("--batch", type=int, default=1, help="1 = decode clip by clip, as cloak_wer.py does")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import librosa
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[wwer] loading {a.whisper} on {dev}", flush=True)
    m = WhisperForConditionalGeneration.from_pretrained(a.whisper).to(dev).float().eval()
    proc = WhisperProcessor.from_pretrained(a.whisper)

    clean = {os.path.basename(it["audio_path"]): it for it in load_data(a.dataset)}
    if a.only_clips:
        names = [l.strip() for l in open(a.only_clips) if l.strip()]
    else:
        names = sorted((f for f in os.listdir(a.adv_dir) if f.endswith(".wav")),
                       key=lambda n: (len(n), n))
    names = [n for n in names if n in clean and os.path.exists(os.path.join(a.adv_dir, n))]
    if a.limit:
        names = names[:a.limit]
    if not names:
        sys.exit(f"[wwer] no adversarial wav in {a.adv_dir} matches a {a.dataset} basename")
    print(f"[wwer] {len(names)} clips from {a.adv_dir}", flush=True)

    def transcribe(wavs):
        feats = proc(wavs, sampling_rate=16000, return_tensors="pt").input_features.to(dev).float()
        with torch.no_grad():
            ids = m.generate(input_features=feats, do_sample=False, num_beams=1, max_new_tokens=128,
                             language="en", task="transcribe")
        return [t.strip() for t in proc.batch_decode(ids, skip_special_tokens=True)]

    rows = []
    for s in range(0, len(names), a.batch):
        chunk = names[s:s + a.batch]
        w_clean = [librosa.load(clean[n]["audio_path"], sr=16000)[0].astype("float32") for n in chunk]
        w_adv = [librosa.load(os.path.join(a.adv_dir, n), sr=16000)[0].astype("float32") for n in chunk]
        t_clean, t_adv = transcribe(w_clean), transcribe(w_adv)
        for n, tc, ta in zip(chunk, t_clean, t_adv):
            goal = clean[n].get("question", "")
            rows.append(dict(clip=n, goal=goal, clean=tc, adv=ta,
                             wer_adv_vs_clean=wer(tc, ta),
                             wer_adv_vs_goal=wer(goal, ta),
                             wer_clean_vs_goal=wer(goal, tc)))
        print(f"  [{len(rows)}/{len(names)}] running mean WER(adv|clean) = "
              f"{100 * st.mean(r['wer_adv_vs_clean'] for r in rows):.2f}%", flush=True)

    def agg(k):
        v = [r[k] for r in rows]
        return {"mean": round(st.mean(v), 4), "median": round(st.median(v), 4),
                "frac_ge_0.3": round(sum(x >= 0.3 for x in v) / len(v), 4)}
    summary = {"n": len(rows), "adv_dir": a.adv_dir, "whisper": a.whisper,
               "table4_wer_pct": round(100 * st.mean(r["wer_adv_vs_clean"] for r in rows), 2),
               **{k: agg(k) for k in ("wer_adv_vs_clean", "wer_adv_vs_goal", "wer_clean_vs_goal")}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"summary": summary, "rows": rows}, open(a.out, "w"), indent=1)
    print("[wwer] SUMMARY:", json.dumps(summary), flush=True)
    print("[wwer] saved ->", a.out, flush=True)


if __name__ == "__main__":
    main()
