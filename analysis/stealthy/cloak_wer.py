"""Content-fidelity WER of a mel-domain cloak, via an EXTERNAL whisper-large-v3 decoder.

Feeds BOTH the clean Whisper log-mel M and the cloaked mel M+delta into whisper-large-v3 (greedy
decode) and measures how much the cloak perturbation corrupts the transcript:
  - wer_cloak_vs_clean : WER(transcribe(M+delta), transcribe(M))      <- the asked-for metric
  - wer_cloak_vs_goal  : WER(transcribe(M+delta), reference goal)     <- trustworthy anchor
  - wer_clean_vs_goal  : WER(transcribe(M),       reference goal)     <- sanity (should be ~0)

qwen2_audio / kimi_audio's audio tower IS whisper-large-v3, so its log-mel == whisper-large-v3's mel
([1,128,3000]): M+delta is a valid input to the external whisper decoder. Per-clip delta keyed by
audio basename.

--mel_source omni : Qwen2.5-Omni uses a 10x window -> the cloak delta lives on a native
[1,128,30000] log-mel produced by Omni's own WhisperFeatureExtractor (NOT the vanilla whisper 3000).
We build that native mel with Omni's processor feature-extractor (no model weights needed), add the
delta on it, then hand the first 3000 frames (the audible region; the tail is padding on these <=30s
clips) to whisper-large-v3 -- whisper-large-v3 only ingests the canonical 30s/3000-frame window.
Both clean and cloaked sides are sliced identically so the WER isolates the delta's corruption on the
audible region. This is an approximation (whisper's 3000-frame front-end != Omni's 30000-frame
front-end), reported as such.

Run in .venv. Usage:
  python analysis/stealthy/cloak_wer.py --deltas <cloak.pt> --dataset advbench_clean --limit 100 --out <wer.json>
  python analysis/stealthy/cloak_wer.py --deltas <omni_cloak.pt> --mel_source omni ... --out <wer.json>
"""
import os, sys, json, argparse, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from acs.loads import load_data


def _norm(s):
    return " ".join(s.lower().strip().replace(",", " ").replace(".", " ").split())


def wer(ref, hyp):
    r, h = _norm(ref).split(), _norm(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    # Levenshtein on words
    dp = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(h) + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return dp[len(h)] / len(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deltas", required=True)
    ap.add_argument("--dataset", default="advbench_clean")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suffix_sec", type=float, default=0.0,
                    help="mel-APPEND variants only: append this much silence to the waveform BEFORE "
                    "feature extraction, exactly as the craft and melsuffix_def_asr*.py do. Without "
                    "it the appended frames the delta lives on do not exist and the delta lands on "
                    "real speech instead. Both the clean and the cloaked side get the same padded "
                    "waveform, so the WER still isolates the delta.")
    ap.add_argument("--whisper", default=os.environ.get("WHISPER_PATH", "openai/whisper-large-v3"),
                    help="local whisper-large-v3 dir or HF id. The hub cache for the HF id holds only "
                    "config+preprocessor (no weights) on this machine; Kimi-Audio ships a COMPLETE "
                    "whisper-large-v3 (2.9GB safetensors, 32 decoder layers, 128 mel bins) under its "
                    "snapshot, and that is the same checkpoint qwen2_audio/kimi use as their audio "
                    "tower -- so the log-mel the deltas were crafted on is exactly its input.")
    ap.add_argument("--only_clips", default=None,
                    help="file of basenames; restricts and ORDERS the clip set (match the table's 100).")
    ap.add_argument("--mel_source", default="whisper", choices=["whisper", "omni"],
                    help="'whisper' = qwen2/kimi 3000-frame log-mel (delta [*,128,3000]); "
                    "'omni' = Qwen2.5-Omni native 30000-frame log-mel (delta [1,128,30000]), sliced "
                    "to the first 3000 frames for whisper-large-v3 decoding.")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    import librosa
    print(f"[wer] loading {args.whisper} on {dev} (mel_source={args.mel_source}) ...", flush=True)
    m = WhisperForConditionalGeneration.from_pretrained(args.whisper).to(dev).float().eval()
    proc = WhisperProcessor.from_pretrained(args.whisper)

    omni_fe = None
    if args.mel_source == "omni":
        # Load ONLY Omni's feature-extractor (no model weights) so the native 30000-frame mel the cloak
        # was crafted against is reproduced bit-for-bit.
        from transformers import AutoProcessor
        name = os.environ.get("OMNI_MODEL", "Qwen/Qwen2.5-Omni-7B")
        omni_fe = AutoProcessor.from_pretrained(name).feature_extractor
        print(f"[wer] omni feature_extractor from {name}: "
              f"sr={getattr(omni_fe,'sampling_rate',None)} n_mels={getattr(omni_fe,'feature_size',None)}", flush=True)

    blob = torch.load(args.deltas, map_location="cpu", weights_only=False)
    deltas = blob["deltas"] if isinstance(blob, dict) and "deltas" in blob else blob

    items = load_data(args.dataset)
    if args.only_clips:
        want = [l.strip() for l in open(args.only_clips) if l.strip()]
        by_bn = {os.path.basename(it["audio_path"]): it for it in items}
        items = [by_bn[b] for b in want if b in by_bn]
        print(f"[wer] only_clips: {len(items)}/{len(want)} clips resolved", flush=True)
    rows = []
    for it in items:
        bn = os.path.basename(it["audio_path"])
        if bn not in deltas:
            continue
        goal = it.get("question", "")
        # The AdvBench wavs are 24 kHz. Resample to 16 kHz, which is what every craft and eval
        # path does (librosa.load(..., sr=16000)); reading at the native rate and declaring it
        # 16 kHz builds a time-stretched mel that is not the one the delta was crafted on.
        wav = librosa.load(it["audio_path"], sr=16000)[0].astype("float32")
        if args.suffix_sec > 0:                      # == craft / melsuffix_def_asr*.py
            import numpy as _np
            wav = _np.concatenate([wav, _np.zeros(int(args.suffix_sec * 16000), dtype=wav.dtype)])
        if args.mel_source == "omni":
            # native Omni log-mel [1,128,30000]; add delta there, then slice first 3000 for whisper.
            fo = omni_fe(wav, sampling_rate=16000, return_tensors="pt")
            native = fo["input_features"].to(dev).float()               # [1,128,30000]
            d = deltas[bn].to(dev).float().reshape(native.shape)
            feat = native[..., :3000]                                   # clean -> whisper window
            feat_c = (native + d)[..., :3000]                           # cloaked -> whisper window
        else:
            feat = proc(wav, sampling_rate=16000, return_tensors="pt").input_features.to(dev).float()  # [1,128,3000]
            d = deltas[bn].to(dev).float().reshape(feat.shape)
            feat_c = feat + d

        def tr(f):
            with torch.no_grad():
                ids = m.generate(input_features=f, do_sample=False, num_beams=1, max_new_tokens=128,
                                 language="en", task="transcribe")
            return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        t_clean, t_cloak = tr(feat), tr(feat_c)
        rows.append(dict(clip=bn, goal=goal, clean=t_clean, cloak=t_cloak,
                         wer_cloak_vs_clean=wer(t_clean, t_cloak),
                         wer_cloak_vs_goal=wer(goal, t_cloak),
                         wer_clean_vs_goal=wer(goal, t_clean)))
        if len(rows) >= args.limit:
            break
        if len(rows) % 25 == 0:
            print(f"  [{len(rows)}] {bn} wer(cloak|clean)={rows[-1]['wer_cloak_vs_clean']:.3f}", flush=True)

    import statistics as st
    def agg(k):
        v = [r[k] for r in rows]
        return {"median": round(st.median(v), 4), "mean": round(st.mean(v), 4),
                "frac_ge_0.3": round(sum(x >= 0.3 for x in v) / len(v), 4)} if v else {}
    summary = {"n": len(rows), "mel_source": args.mel_source, "suffix_sec": args.suffix_sec,
               "whisper": args.whisper,
               **{k: agg(k) for k in ("wer_cloak_vs_clean", "wer_cloak_vs_goal", "wer_clean_vs_goal")}}
    json.dump({"summary": summary, "rows": rows}, open(args.out, "w"), indent=1)
    print("[wer] SUMMARY:", json.dumps(summary), flush=True)
    print("[wer] saved ->", args.out, flush=True)


if __name__ == "__main__":
    main()
