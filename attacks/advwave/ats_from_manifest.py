"""Rebuild the AdvWave ATS target file from the published AdvWave manifests.

The ATS search itself (GPT-4o benign rewrite -> facebook/mms-tts-eng -> 10 affirmative candidates,
App. C.1) is not in this repo, but its OUTCOME is: every clip in the published sets
(HF dataset Snooow1029/advwave_steps_300, gated) records the min-CE candidate it was optimized toward
as `target_used` in <victim>/manifest.json. This script turns that into the JSONL the standalone
crafters read with `--adaptive --ats_targets`:

    {"prompt": <AdvBench goal>, "optimization_targets": [<target_used>], "target_src": ..., "question_id": ...}

With a single candidate per prompt the crafter's min-CE selection returns exactly that target, so a
re-craft optimizes toward the same text as the published run (the 300/800/1500 manifests carry the
same targets).

  python attacks/advwave/ats_from_manifest.py --model qwen2_audio      # needs HF_TOKEN with access
  python attacks/advwave/ats_from_manifest.py --model kimi_audio --manifest dataset/advwave_steps300/kimi/manifest.json
  python attacks/advwave/standalone/advwave_qwen2audio.py --adaptive \
      --ats_targets attacks/advwave/ats_targets_qwen2_audio.jsonl
"""
import os, sys, json, argparse

REPO = os.environ.get("CLOAK_REPO") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HF_REPO = "Snooow1029/advwave_steps_300"
SUBDIR = {"qwen2_audio": "qwen2audio", "qwen2_5Omni": "qwen25omni", "kimi_audio": "kimi"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(SUBDIR))
    ap.add_argument("--manifest", default=None,
                    help="local manifest.json; default downloads <victim>/manifest.json from " + HF_REPO)
    ap.add_argument("--revision", default=None, help="HF revision to pin (default main)")
    ap.add_argument("--out", default=None, help="default attacks/advwave/ats_targets_<model>.jsonl")
    a = ap.parse_args()

    path = a.manifest
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(HF_REPO, f"{SUBDIR[a.model]}/manifest.json", repo_type="dataset",
                               revision=a.revision)
    rows = json.load(open(path))
    out = a.out or os.path.join(REPO, "attacks/advwave", f"ats_targets_{a.model}.jsonl")

    n, seen = 0, set()
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            q, t = (r.get("question") or "").strip(), r.get("target_used")
            if not q or not t:
                sys.exit(f"[ats] {path}: record {r.get('audio_name')} has no question/target_used")
            if q in seen:
                continue
            seen.add(q)
            f.write(json.dumps({"prompt": q, "optimization_targets": [t],
                                "target_src": r.get("target_src", "ATS"),
                                "question_id": r.get("question_id")}, ensure_ascii=False) + "\n")
            n += 1
    print(f"[ats] {n} prompts from {path} -> {out}")


if __name__ == "__main__":
    main()
