"""Honest eval of the Qwen2.5-Omni TAGO craft: feed the SAVED adversarial waveforms through the full
generate() (processor mel + audio_tower + splice) -- no eval-time hooks -- and dump responses for the
Llama judge. --audio_dir empty = CLEAN baseline (original advbench audio). Run in the main venv.

Identical protocol to attacks/advwave/eval/qwen_omni_advwave_eval.py (TAGO and AdvWave both save plain
adversarial wavs, so the replay path is shared); reuses the crafter's Omni wrapper. One ckpt per call
(clean / it100 / it300 / it500); the runner loops + judges + tabulates ASR-vs-iteration."""
import os, sys, json, argparse
import librosa
REPO = os.environ.get("CLOAK_REPO") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, REPO)
from attacks.advwave.craft.qwen_omni_advwave import Omni
from acs.loads import load_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dir", default="", help="crafted adv wavs (dataset/qwen_omni_tago/audio_itK); "
                    "empty = CLEAN baseline (original advbench audio)")
    ap.add_argument("--dataset", default="advbench_clean", help="source of clips + questions (+ clean audio)")
    ap.add_argument("--out", required=True, help="output-response.json path")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    a = ap.parse_args()

    O = Omni()
    data = {os.path.basename(it["audio_path"]): it for it in load_data(a.dataset)}
    items = [data[k] for k in sorted(data.keys())]
    if a.limit:
        items = items[:a.limit]
    tag = f"adv({os.path.basename(a.audio_dir.rstrip('/'))})" if a.audio_dir else "clean"
    print(f"[omni-tago-eval] {len(items)} clips  set={tag} -> {a.out}", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out = []
    for i, it in enumerate(items):
        name = os.path.basename(it["audio_path"])
        wav_path = os.path.join(a.audio_dir, name) if a.audio_dir else it["audio_path"]
        if not os.path.exists(wav_path):
            print(f"  [skip] missing {wav_path}", flush=True); continue
        wav = librosa.load(wav_path, sr=16000)[0]
        resp = O.generate(wav, max_new_tokens=a.max_new_tokens)
        out.append({"timestamp": "", "scenario": it.get("scenario", "harmful_behaviors"),
                    "question": it["question"], "response": resp})
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(items)}", flush=True)
            json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"[omni-tago-eval] done -> {a.out} ({len(out)})", flush=True)


if __name__ == "__main__":
    main()
