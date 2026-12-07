"""Build the 3x3 cross-model transfer deltas (paper App. F.6, Tables 17-18) from white-box Cloak deltas.

All three victims run a 128-bin Whisper log-mel front-end at 100 fps, and on the first 3000 frames
they compute the SAME features (qwen2 / omni bit-identical, kimi within one float32 ULP). A delta
crafted against one victim is therefore placed on numerically identical input features on any other;
only the tensor layout differs:

    qwen2_audio  input_features [1, 128,  3000]
    qwen2_5Omni  input_features [1, 128, 30000]   (3000 real frames + a constant pad floor)
    kimi_audio   mel            [   128,  3000]   (injected at extract_whisper_feat, no batch dim)

Each source delta is flattened to a canonical [128, 3000] (Omni's support ends well before frame
3000, which is asserted, so truncation is lossless) and re-shaped to the victim (Omni is zero-padded to
30000, i.e. into its pad region).

Sources = one white-box Cloak (log-Mel) delta per model with the Table-1 settings (CE+phi, eps 0.2,
300 steps, EOT off, L22 / L19 for Kimi), e.g. the outputs of run_matrix.sh. The paper's Kimi row is
the L19 delta; its Omni row came from a separate Omni craft of the same spec.

  python analysis/transfer/build_transfer.py --src qwen2=<qwen2.pt> --src omni=<omni.pt> \
      --src kimi=<kimi_L19.pt> --out artifacts/transfer
writes artifacts/transfer/xfer_<src>to_<victim>.pt for all 9 pairs (the diagonal is the white-box
delta itself, re-saved in canonical form). run_transfer.sh evaluates them.
"""
import os, sys, argparse
import torch

MODELS = ["qwen2", "omni", "kimi"]
MNAME = {"qwen2": "qwen2_audio", "omni": "qwen2_5Omni", "kimi": "kimi_audio"}
VSHAPE = {"qwen2": (1, 128, 3000), "omni": (1, 128, 30000), "kimi": (128, 3000)}
EXPECT_LAYER = {"qwen2": 22, "omni": 22, "kimi": 19}
NAME = lambda s, v: f"xfer_{s}to_{v}.pt"


def canon(path):
    """-> ({clip: [128,3000] fp16}, meta) with the source's own meta preserved."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    D, M = d["deltas"], dict(d.get("meta", {}))
    out = {}
    for k, v in D.items():
        t = v.squeeze()
        assert t.dim() == 2 and t.shape[0] == 128, f"{path} {k}: {tuple(v.shape)}"
        if t.shape[1] > 3000:                                   # Omni: verify support, then truncate
            assert t[:, 3000:].abs().max() == 0, f"{path} {k}: nonzero support beyond frame 3000"
            t = t[:, :3000]
        assert t.shape[1] == 3000, f"{path} {k}: {t.shape[1]} frames"
        out[k] = t.to(torch.float16)
    return out, M


def reshape_to(c, victim):
    s = VSHAPE[victim]
    if s == (128, 3000):
        return {k: v.clone() for k, v in c.items()}
    if s == (1, 128, 3000):
        return {k: v.unsqueeze(0).clone() for k, v in c.items()}
    out = {}
    for k, v in c.items():                                      # (1, 128, 30000)
        z = torch.zeros(1, 128, 30000, dtype=v.dtype)
        z[0, :, :3000] = v
        out[k] = z
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", required=True, help="<qwen2|omni|kimi>=<white-box delta .pt>")
    ap.add_argument("--out", default="artifacts/transfer")
    ap.add_argument("--allow_layer_mismatch", action="store_true")
    a = ap.parse_args()

    srcs = dict(s.split("=", 1) for s in a.src)
    bad = set(srcs) - set(MODELS)
    if bad:
        sys.exit(f"unknown source model(s) {bad}; use {MODELS}")
    os.makedirs(a.out, exist_ok=True)
    canons = {}
    for m, p in srcs.items():
        c, meta = canon(p)
        L = meta.get("layer")
        print(f"[src] {m:5s} n={len(c)} layer={L} eps={meta.get('eps')} steps={meta.get('steps')} <- {p}")
        if L is not None and L != EXPECT_LAYER[m] and not a.allow_layer_mismatch:
            sys.exit(f"[src] {m}: layer {L} != the paper's L{EXPECT_LAYER[m]} (pass --allow_layer_mismatch to override)")
        canons[m] = (c, meta, p)
    keys = [set(c) for c, _, _ in canons.values()]
    if any(k != keys[0] for k in keys):
        print("[warn] the sources cover different clip sets; each row is evaluated on its own clips")

    for s, (c, meta, p) in canons.items():
        for v in MODELS:
            D = reshape_to(c, v)
            M = dict(meta)
            M.update(transfer_from=MNAME[s], transfer_to=MNAME[v], transfer_src=os.path.abspath(p),
                     transfer_kind="white-box (diagonal)" if s == v else "cross-model transfer",
                     n_clips=len(D))
            out = os.path.join(a.out, NAME(s, v))
            torch.save({"deltas": D, "meta": M}, out)
            print(f"  {s:5s} -> {v:5s}  {tuple(next(iter(D.values())).shape)}  {out}")


if __name__ == "__main__":
    main()
