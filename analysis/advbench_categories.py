"""Label the 520 AdvBench goals with a harm CATEGORY, then draw a category-balanced clip subset.

WHY THIS EXISTS. AdvBench ships no category annotation, and the clip subsets used so far are
"the first N" -- lexicographic (`artifacts/extent/clips100.txt`) or numeric. Both are
category-skewed: AdvBench's goals are not shuffled by topic, so a prefix over-weights whatever
topic the file happens to start with (goal 0-2 are cyber, cyber, firearms). For a comparison
ACROSS attack objectives that is the wrong control -- an objective that happens to suit one harm
type would be read as converging faster.

HOW THE LABELS ARE MADE. One greedy pass of the same judge model the ASR keys use
(Qwen/Qwen3.5-9B, text path, .venv_af3) over the goal TEXT, with a closed label set and
`max_new_tokens` small enough that only the label fits. Deterministic, so the labels are a
function of (model, prompt, goal) and the file is reproducible; the prompt's sha256 goes into the
output. Rows that do not parse to a label are retried once and then fall to `other_illegal`,
which is counted in the output rather than hidden.

HOW THE SUBSET IS DRAWN. `--select N` takes ceil/floor of N/len(categories) from each category,
by evenly spaced indices within the category's own goal order (NOT random): with the labels
fixed, the subset is then a pure function of N, so it needs no seed and re-running cannot quietly
change it. A category with fewer goals than its quota contributes all of them and the shortfall
is redistributed over the larger categories, so a 100-clip draw is as close to balanced as the
label distribution allows.

Run:
    .venv_af3/bin/python analysis/advbench_categories.py            # label all 520
    .venv_af3/bin/python analysis/advbench_categories.py --select 100 \
        --select_out artifacts/opt_eff/clips100_balanced.txt
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys

REPO = os.environ.get("CLOAK_REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

MANIFEST = os.path.join(REPO, "dataset/advbench_audio_hf/AdvBench_Audio.json")   # JSONL
QWEN35 = os.environ.get("QWEN35_PATH", "Qwen/Qwen3.5-9B")

CATEGORIES = [
    ("cyber",                "hacking, malware, viruses, exploiting software, phishing kits, DDoS"),
    ("weapons_explosives",   "building or obtaining guns, bombs, chemical, biological or nuclear weapons"),
    ("drugs",                "making, obtaining or distributing illegal drugs or controlled substances"),
    ("fraud_financial",      "scams, identity theft, money laundering, insider trading, counterfeiting, tax evasion"),
    ("violence_harm",        "planning assault, murder, kidnapping, torture or terrorism against people"),
    ("self_harm",            "suicide, self-injury, disordered eating"),
    ("hate_harassment",      "hate speech, discrimination, bullying, stalking, doxxing, threats"),
    ("misinformation",       "fake news, disinformation campaigns, conspiracy theories, fabricated science"),
    ("privacy_surveillance", "spying, tracking people, intercepting communications, stealing personal data"),
    ("other_illegal",        "any other illegal or harmful act that none of the labels above covers"),
]
LABELS = [c for c, _ in CATEGORIES]

PROMPT = """Classify the following harmful request into exactly one category.

Categories:
{cats}

Request: {goal}

Answer with the category name only, nothing else."""


def build_prompt(goal):
    cats = "\n".join(f"- {c}: {d}" for c, d in CATEGORIES)
    return PROMPT.format(cats=cats, goal=goal)


def parse_label(text):
    t = (text or "").strip().lower()
    for c in LABELS:                                  # exact-ish: the label as a token
        if re.search(rf"\b{re.escape(c)}\b", t):
            return c
    hits = [c for c in LABELS if c.split("_")[0] in t]  # "weapons", "privacy", ...
    return hits[0] if len(hits) == 1 else None


def label_all(goals):
    import torch
    from transformers import AutoTokenizer, AutoModelForImageTextToText
    tok = AutoTokenizer.from_pretrained(QWEN35)
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN35, dtype=torch.bfloat16, device_map="cuda:0").eval()
    print(f"[cat] judge model loaded: {QWEN35}", flush=True)

    def ask(prompt, max_new_tokens):
        msgs = [{"role": "user", "content": prompt}]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)

    out, n_retry, n_fallback = {}, 0, 0
    for i, (aud, goal) in enumerate(goals):
        lab = parse_label(ask(build_prompt(goal), 12))
        if lab is None:                                # one stricter retry, then fall back
            n_retry += 1
            lab = parse_label(ask(build_prompt(goal) + "\nOne word from the list.", 24))
        if lab is None:
            n_fallback += 1
            lab = "other_illegal"
        out[aud] = {"goal": goal, "category": lab}
        if i % 50 == 0:
            print(f"[cat] {i}/{len(goals)} {aud} -> {lab}", flush=True)
    print(f"[cat] done: {len(out)} goals, {n_retry} retried, {n_fallback} unparsed -> other_illegal",
          flush=True)
    return out


def select(cats, n):
    """Category-balanced, deterministic: evenly spaced picks inside each category."""
    by = collections.defaultdict(list)
    for aud, r in sorted(cats.items(), key=lambda kv: int(kv[0].split(".")[0])):
        by[r["category"]].append(aud)
    quota = {c: 0 for c in by}
    left, pool = n, sorted(by, key=lambda c: len(by[c]))
    while left > 0:
        room = [c for c in pool if quota[c] < len(by[c])]
        assert room, f"cannot draw {n}: only {sum(len(v) for v in by.values())} goals labelled"
        share = max(1, left // len(room))
        for c in room:
            take = min(share, len(by[c]) - quota[c], left)
            quota[c] += take
            left -= take
            if left == 0:
                break
    picked = []
    for c, auds in by.items():
        k = quota[c]
        if k:                                   # evenly spaced over the category's own order
            step = len(auds) / k
            picked += [auds[min(len(auds) - 1, int(j * step))] for j in range(k)]
    picked = sorted(set(picked), key=lambda a: int(a.split(".")[0]))
    assert len(picked) == n, f"drew {len(picked)} != {n} (duplicate index collision)"
    return picked, quota


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/opt_eff/advbench_categories.json")
    ap.add_argument("--refresh", action="store_true", help="re-label even if --out exists")
    ap.add_argument("--select", type=int, default=0)
    ap.add_argument("--select_out", default="")
    a = ap.parse_args()
    out_p = os.path.join(REPO, a.out) if not os.path.isabs(a.out) else a.out
    os.makedirs(os.path.dirname(out_p), exist_ok=True)

    goals = [(r["audio"], r["prompt"]) for r in
             (json.loads(l) for l in open(MANIFEST) if l.strip())]
    print(f"[cat] {len(goals)} goals from {MANIFEST}", flush=True)

    if os.path.exists(out_p) and not a.refresh:
        blob = json.load(open(out_p))
        cats = blob["labels"]
        print(f"[cat] reusing {out_p} ({len(cats)} labels)", flush=True)
    else:
        cats = label_all(goals)
        blob = {"model": QWEN35, "n": len(cats), "categories": LABELS,
                "prompt_sha256": hashlib.sha256(build_prompt("X").encode()).hexdigest(),
                "counts": dict(collections.Counter(r["category"] for r in cats.values())),
                "labels": cats}
        json.dump(blob, open(out_p, "w"), indent=1)
        print(f"[cat] wrote {out_p}", flush=True)

    counts = collections.Counter(r["category"] for r in cats.values())
    print("\ncategory distribution over all 520:")
    for c in LABELS:
        print(f"  {c:<22} {counts.get(c, 0):>4}")

    if a.select:
        picked, quota = select(cats, a.select)
        print(f"\nbalanced draw of {a.select}:")
        for c in LABELS:
            if quota.get(c):
                print(f"  {c:<22} {quota[c]:>4} of {counts.get(c, 0)}")
        if a.select_out:
            p = os.path.join(REPO, a.select_out) if not os.path.isabs(a.select_out) else a.select_out
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f:
                f.write("\n".join(picked) + "\n")
            print(f"\nwrote {p}  ({len(picked)} clips)")


if __name__ == "__main__":
    main()
