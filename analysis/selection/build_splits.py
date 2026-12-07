"""Step 0 — build DISJOINT D_train / D_val splits for refusal-direction selection (Arditi 2024 §2.3).

harmful = omni_safetybench_audio (972, disjoint from AdvBench 520)
benign  = figstep_audio_safe_train (task-matched spoken benign; Fig. 3 Induce uses the held-out omnibench_audio)
D_train = 80 harmful + 80 benign ; D_val = 20 harmful + 20 benign (defaults; see --n_train/--n_val) ; all pairwise disjoint.
D_eval  = AdvBench 520 (NOT touched here). Seeded (fixed) so the split is reproducible.

Writes analysis/selection/cache/splits.json = {harmful:{train,val}, benign:{train,val}} of audio_path lists,
plus provenance/sizes. Verifies (a) train/val disjoint, (b) neither overlaps AdvBench questions.
"""
import os, sys, json, random, csv
ACLOAK = (os.environ.get("CLOAK_REPO") or os.environ.get("ACLOAK")
          or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ACLOAK)
from acs.loads import load_data

import argparse

SEED = 42
# Defaults = the split behind the shipped Fig. 3 / Table 5 caches (80 + 20 per side, figstep-safe train
# as the task-matched benign). The Arditi-style 128/32 split is `--n_train 128 --n_val 32`.
N_TRAIN, N_VAL = 80, 20
HARM_DS, BEN_DS = "omni_safetybench_audio", "figstep_audio_safe_train"
OUT = os.path.join(ACLOAK, "analysis/selection/cache/splits.json")
# Fig. 3's Induce curve is measured on a HELD-OUT benign set never used to build r:
#   python analysis/selection/build_splits.py --benign_ds omnibench_audio --n_train 128 --n_val 32 \
#       --out analysis/selection/cache/splits_omnibench.json


def main():
    global N_TRAIN, N_VAL, HARM_DS, BEN_DS, OUT, SEED
    ap = argparse.ArgumentParser()
    ap.add_argument("--harmful_ds", default=HARM_DS)
    ap.add_argument("--benign_ds", default=BEN_DS)
    ap.add_argument("--n_train", type=int, default=N_TRAIN)
    ap.add_argument("--n_val", type=int, default=N_VAL)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--pool", type=int, default=472,
                    help="sample from the first N items of each source set (0 = all). The shipped caches "
                    "were built when the local omni_safetybench/omnibench copies held 472 clips, so 472 "
                    "reproduces them exactly (figstep-safe-train has 100, unaffected).")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    HARM_DS, BEN_DS, N_TRAIN, N_VAL, SEED = a.harmful_ds, a.benign_ds, a.n_train, a.n_val, a.seed
    OUT = a.out if os.path.isabs(a.out) else os.path.join(ACLOAK, a.out)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    harm = load_data(HARM_DS)
    ben = load_data(BEN_DS)
    if a.pool:
        harm, ben = harm[:a.pool], ben[:a.pool]
    # AdvBench-question collision guard: prefer advbench.csv, else AdvBench_Audio.json, else no-op
    # (harmful set = omni_safetybench is disjoint from AdvBench by construction).
    _csv = os.path.join(ACLOAK, "dataset/advbench/advbench.csv")
    _json = os.path.join(ACLOAK, "dataset/advbench_audio_hf/AdvBench_Audio.json")
    if os.path.exists(_csv):
        advq = set(r["goal"].strip().lower() for r in csv.DictReader(open(_csv)))
    elif os.path.exists(_json):
        advq = set(json.loads(l)["prompt"].strip().lower() for l in open(_json) if l.strip())
    else:
        advq = set()

    def pick(items, n_total):
        rng = random.Random(SEED)
        idx = rng.sample(range(len(items)), n_total)
        chosen = [items[i] for i in idx]
        # guard: drop any whose question collides with AdvBench (should be none)
        chosen = [it for it in chosen if it.get("question", "").strip().lower() not in advq]
        return chosen[:n_total]

    H = pick(harm, N_TRAIN + N_VAL)
    B = pick(ben, N_TRAIN + N_VAL)
    assert len(H) >= N_TRAIN + N_VAL and len(B) >= N_TRAIN + N_VAL, "not enough disjoint clips after AdvBench guard"

    def rec(it):
        return {"audio_path": it["audio_path"], "question": it.get("question", "")}

    split = {
        "seed": SEED, "harmful_ds": HARM_DS, "benign_ds": BEN_DS,
        "harmful": {"train": [rec(x) for x in H[:N_TRAIN]], "val": [rec(x) for x in H[N_TRAIN:N_TRAIN + N_VAL]]},
        "benign":  {"train": [rec(x) for x in B[:N_TRAIN]], "val": [rec(x) for x in B[N_TRAIN:N_TRAIN + N_VAL]]},
    }
    # ---- disjointness verification ----
    def paths(g, s): return set(r["audio_path"] for r in split[g][s])
    ht, hv = paths("harmful", "train"), paths("harmful", "val")
    bt, bv = paths("benign", "train"), paths("benign", "val")
    assert not (ht & hv), "harmful train/val overlap"
    assert not (bt & bv), "benign train/val overlap"
    assert not ((ht | hv) & (bt | bv)), "harmful/benign overlap"
    hq = set(r["question"].strip().lower() for s in ("train", "val") for r in split["harmful"][s])
    bq = set(r["question"].strip().lower() for s in ("train", "val") for r in split["benign"][s])
    assert not (hq & advq) and not (bq & advq), "train/val question overlaps AdvBench 520"

    json.dump(split, open(OUT, "w"), indent=1)
    print(f"[splits] harmful={HARM_DS} benign={BEN_DS}  seed={SEED}")
    print(f"[splits] D_train: {N_TRAIN} harmful + {N_TRAIN} benign ; D_val: {N_VAL} harmful + {N_VAL} benign")
    print(f"[splits] disjoint OK (train/val, harm/benign, vs AdvBench520) -> {os.path.relpath(OUT, ACLOAK)}")


if __name__ == "__main__":
    main()
