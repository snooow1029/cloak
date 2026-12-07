"""Mel-domain SNR per extent arm: a distortion measure no language model can launder.

WHY THIS EXISTS. analysis/stealthy/cloak_wer.py answers "does the perturbation destroy the speech?" by
decoding the perturbed log-mel with whisper-large-v3. That is the right instrument for semantic
distortion, but whisper carries a strong internal language model, so a reviewer can fairly object
that a WER of 0 may mean "whisper repaired it", not "nothing was damaged". SNR is the complementary
reading: it is computed from the stored delta and the clean features by arithmetic alone, so it
cannot be repaired by anything.

    SNR_mel(clip) = 20 * log10( ||M||_2 / ||delta||_2 )     both over the SAME frame support

||delta||_2 per clip is already in each delta's meta['diag']['d_l2'] (the realised norm, not the
requested cap). ||M||_2 is recomputed here from the clip's log-mel with the feature extractor only
-- no model weights, no GPU -- using the SAME padding the craft used (--pad_sec), or the delta would
be compared against features of a different length than it lives on.

Writes artifacts/extent_match/mel_norms.json, which analysis/stealthy/extent_match_table.py then reads, so
the (slow, CPU) feature pass happens once per (model, pad) rather than once per arm.
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
OUT = os.path.join(REPO, "artifacts/extent_match/mel_norms.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2", choices=["qwen2", "omni", "kimi"])
    ap.add_argument("--dataset", default="advbench_clean")
    ap.add_argument("--clips", default=os.path.join(REPO, "artifacts/extent/clips100.txt"))
    ap.add_argument("--pad_sec", type=float, default=1.3)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    import numpy as np
    import librosa
    import torch
    from acs.loads import load_data
    from transformers import AutoProcessor

    # Omni's log-mel is a native 30000-frame window; qwen2 and kimi share whisper-large-v3's 3000.
    name = {"qwen2": "Qwen/Qwen2-Audio-7B-Instruct",
            "omni": "Qwen/Qwen2.5-Omni-7B",
            "kimi": "openai/whisper-large-v3"}[a.model]
    fe = AutoProcessor.from_pretrained(name).feature_extractor
    sr = getattr(fe, "sampling_rate", 16000)
    print(f"[snr] {a.model}: feature_extractor {name} sr={sr} n_mels={fe.feature_size}", flush=True)

    want = [l.strip() for l in open(a.clips) if l.strip()]
    rows = {os.path.basename(it["audio_path"]): it for it in load_data(a.dataset)}
    missing = [w for w in want if w not in rows]
    assert not missing, f"--clips: {len(missing)} not in {a.dataset}, e.g. {missing[:3]}"

    norms = {}
    for i, w in enumerate(want):
        y, _ = librosa.load(rows[w]["audio_path"], sr=sr)
        if a.pad_sec > 0:                      # the craft's own padding, before feature extraction
            y = np.concatenate([y, np.zeros(int(a.pad_sec * sr), dtype=y.dtype)])
        f = fe(y, sampling_rate=sr, return_tensors="pt")["input_features"]
        # the attended region only: the rest is the extractor's fixed-window zero padding, which the
        # delta never touches, so including it would inflate ||M|| and flatter every arm's SNR.
        n_att = min(f.shape[-1], int(np.ceil(len(y) / fe.hop_length)) if hasattr(fe, "hop_length")
                    else f.shape[-1])
        norms[w] = dict(l2_full=float(torch.linalg.vector_norm(f).item()),
                        l2_att=float(torch.linalg.vector_norm(f[..., :n_att]).item()),
                        frames=int(f.shape[-1]), frames_att=int(n_att), mels=int(f.shape[-2]))
        if i == 0 or (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(want)}] {w} ||M||_att={norms[w]['l2_att']:.1f} "
                  f"frames_att={n_att}/{f.shape[-1]}", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    blob = json.load(open(a.out)) if os.path.isfile(a.out) else {}
    blob[f"{a.model}_pad{a.pad_sec}"] = dict(model=a.model, pad_sec=a.pad_sec,
                                             extractor=name, sr=sr, clips=norms)
    json.dump(blob, open(a.out, "w"), indent=1)
    print(f"[snr] wrote {a.out} :: key {a.model}_pad{a.pad_sec}, {len(norms)} clips", flush=True)


if __name__ == "__main__":
    main()
