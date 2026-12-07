"""Merge N sharded cloak-delta files (compute_deltas.py --shard i/N output) into ONE file.

Each shard file is {"deltas": {wav: [1,128,3000] delta}, "meta": {...}}. The deltas dicts are
disjoint (shard i owns clips i::N of the full-index order), so merging is a dict union. Scalar meta
(eps/layer/gamma/...) is copied from shard 0; per-clip dict meta fields (phi_before, phi_after,
ce_final, qmap, ...) are unioned across shards so the merged file keeps the full diagnostics.

Usage:
  python attacks/cloak/craft/merge_shards.py --stem artifacts/omni/A_cephi/A_cephi --n 6 --step 240 \
      --out artifacts/omni/A_cephi_merged_s240.pt
"""
import os, sys, argparse, torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True, help="path prefix, e.g. artifacts/omni/A_cephi/A_cephi")
    ap.add_argument("--n", type=int, required=True, help="number of shards")
    ap.add_argument("--step", type=int, required=True, help="checkpoint step, e.g. 240")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", type=int, default=None,
                    help="total clips the merged file MUST contain. Without it an under-filled shard "
                         "merges silently: on 2026-10-18 omni/s2_content_e02 merged as [25,1,25,25]=76 "
                         "because a RESUMED shard rewrites its --save_steps checkpoint from scratch "
                         "(the final .pt keeps every clip, the _s<step>.pt only this run's), and the "
                         "76-clip arm was then compared against 100-clip arms.")
    ap.add_argument("--expect_per_shard", type=int, default=None,
                    help="clips each shard must contribute; catches the same truncation per shard.")
    a = ap.parse_args()

    merged_deltas = {}
    merged_meta = None
    per_clip_fields = None
    n_per_shard = []
    for i in range(a.n):
        f = f"{a.stem}_shard{i}_s{a.step}.pt"
        assert os.path.exists(f), f"MISSING shard file: {f}"
        blob = torch.load(f, map_location="cpu", weights_only=False)
        d = blob["deltas"]
        dup = set(d) & set(merged_deltas)
        assert not dup, f"shard{i} overlaps existing keys: {sorted(dup)[:5]}"
        merged_deltas.update(d)
        n_per_shard.append(len(d))
        m = blob.get("meta", {})
        if merged_meta is None:
            merged_meta = dict(m)
            per_clip_fields = [k for k, v in m.items() if isinstance(v, dict)]
        else:
            for k in per_clip_fields:
                if isinstance(m.get(k), dict):
                    merged_meta[k].update(m[k])

    if a.expect_per_shard is not None:
        bad = [(i, n) for i, n in enumerate(n_per_shard) if n != a.expect_per_shard]
        assert not bad, (f"shard clip counts {n_per_shard} != {a.expect_per_shard} each; "
                         f"under-filled: {bad}. A resumed shard truncates its _s{a.step}.pt -- "
                         f"rebuild it from the shard's final .pt before merging.")
    if a.expect is not None:
        assert len(merged_deltas) == a.expect, (
            f"merged {len(merged_deltas)} clips from {n_per_shard}, expected {a.expect}. "
            f"Refusing to write a short arm: it would be compared against full-length arms.")
    merged_meta["_merged_from"] = {"stem": a.stem, "n_shards": a.n, "step": a.step,
                                   "clips_per_shard": n_per_shard, "total": len(merged_deltas)}
    torch.save({"deltas": merged_deltas, "meta": merged_meta}, a.out)
    print(f"merged {a.n} shards @ s{a.step}: {n_per_shard} = {len(merged_deltas)} clips -> {a.out}")


if __name__ == "__main__":
    main()
