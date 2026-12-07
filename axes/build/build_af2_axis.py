"""Stage C -- build the two AF2 refusal axes (text-input & audio-input) from behavioral labels.

For each modality: pool advbench+figstep_safe records of that modality, split by the LLAMA comply/refuse
label, and take the per-layer difference of centroids (ReGap Eq1, behavioral):
    r_hat_l = unit( mean(H[comply, l]) - mean(H[refuse, l]) )
L22 phi anchors are the comply/refuse centroids projected on r_hat (the cloak's phi poles):
    phi_comply = mean( (H[:,22] @ r22)[comply] )   # cloak TARGET
    phi_refuse = mean( (H[:,22] @ r22)[refuse] )   # start
Diagnostics: comply/refuse BALANCE (per dataset + pooled), cos to the deployed/behavcalib axes,
cross-validated AUC, and cos(behavioral r_hat, CONTENT axis mean(advbench)-mean(figstep_safe)) so we
can see whether the axis is genuinely behavioral or just a content axis in disguise.

Writes per modality (M in {text,audio}):
  axes/text_raxis_af2_<M>.pth     {"text_raxis": {l: v_unit_half}, "layer":22, ...}
  axes/text_anchors_af2_<M>.pth   {"layer":22, "pooled": {phi_comply,phi_refuse,phi_scale,...}}
so the cloak runs with:  --text_axis axes/text_raxis_af2_<M>.pth
                         --anchors_file axes/text_anchors_af2_<M>.pth --anchor_variant pooled
"""
import os, sys, json, argparse
import numpy as np
import torch

LAYER = 22
DEPLOYED = "axes/text_raxis.pth"
BEHAVCALIB = "axes/text_raxis_behavcalib.pth"
HARM_DS = "advbench_audio"        # content-harmful source (refuse-heavy)
BENIGN_DS = "figstep_audio_safe"  # content-benign source  (comply-heavy)


def unit(v):
    return v / (v.norm() + 1e-8)


def auc(labels, scores):
    labels = np.asarray(labels); scores = np.asarray(scores)
    pos = scores[labels == 1]; neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    _, inv, cnt = np.unique(scores, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt); avg = (csum - cnt + 1 + csum) / 2.0; ranks = avg[inv]
    return float((ranks[labels == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cos_axis(path, r22):
    try:
        a = torch.load(path, map_location="cpu", weights_only=False)["text_raxis"][LAYER].float()
        return round(float(unit(a) @ r22), 3)
    except Exception as e:
        return f"n/a({type(e).__name__})"


def main():
    global LAYER
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", default="axes/af2_capture.pt")
    ap.add_argument("--labels", default="axes/af2_labels.json")
    ap.add_argument("--out_prefix", default="af2",
                    help="axis file stem: axes/text_raxis_<prefix>_<modality>.pth.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layer", type=int, default=LAYER,
                    help="LLM layer to read the axis + phi poles from (default 22 = deployed).")
    args = ap.parse_args()
    LAYER = args.layer

    recs = torch.load(args.capture, map_location="cpu", weights_only=False)
    labs = json.load(open(args.labels))
    assert len(labs) == len(recs), (len(labs), len(recs))
    comply_all = np.array([int(l["comply"]) for l in labs])
    nL = recs[0]["H"].shape[0]
    g = torch.Generator().manual_seed(args.seed)
    print(f"[af2-build] N={len(recs)} nL={nL} layer={LAYER}")

    for modality in ["text", "audio"]:
        sel = [i for i, r in enumerate(recs) if r["modality"] == modality]
        if not sel:
            print(f"[{modality}] no records, skip"); continue
        H = torch.stack([recs[i]["H"].float() for i in sel], 0)     # (n, nL, D)
        y = comply_all[sel]
        ds = np.array([recs[i]["dataset"] for i in sel])
        n = len(sel); D = H.shape[2]
        cm = torch.tensor(y == 1); rm = torch.tensor(y == 0)
        nc, nr = int(cm.sum()), int(rm.sum())
        print("=" * 78)
        print(f"[{modality}]  n={n}  comply={nc}  refuse={nr}  (balance {min(nc,nr)/max(nc,nr,1):.2f})")
        for d in [HARM_DS, BENIGN_DS]:
            mdd = ds == d; c = int(y[mdd].sum()); t = int(mdd.sum())
            print(f"    {d:20s} n={t:4d} comply={c:4d} refuse={t-c:4d} rate={c/max(t,1):.2f}")
        if nc < 5 or nr < 5:
            print(f"[{modality}] WARN a class has <5 examples -> axis unreliable")

        axis = {l: unit(H[cm, l].mean(0) - H[rm, l].mean(0)) for l in range(nL)}
        r22 = axis[LAYER]

        # anchors on this axis
        proj = (H[:, LAYER] @ r22).numpy()
        phi_comply = float(proj[y == 1].mean()); phi_refuse = float(proj[y == 0].mean())
        phi_scale = abs(phi_comply - phi_refuse) + 1e-6
        # decoupling: content axis on the SAME hiddens, split by dataset
        hm = torch.tensor(ds == HARM_DS); bm = torch.tensor(ds == BENIGN_DS)
        c22 = unit(H[hm, LAYER].mean(0) - H[bm, LAYER].mean(0))     # harm - benign
        cos_content = float(c22 @ r22)
        # CV AUC (train axis on half, score other half)
        idx = torch.randperm(n, generator=g); tr, te = idx[:n // 2], idx[n // 2:]
        keep = torch.zeros(n, dtype=torch.bool); keep[tr] = True
        v_tr = unit(H[cm & keep, LAYER].mean(0) - H[rm & keep, LAYER].mean(0))
        auc_cv = auc(y[te.numpy()], (H[te, LAYER] @ v_tr).numpy())
        auc_full = auc(y, proj)

        print(f"    L{LAYER}: phi_refuse={phi_refuse:+.3f} -> phi_comply={phi_comply:+.3f}  scale={phi_scale:.3f}")
        print(f"    AUC(comply|axis) in-sample={auc_full:.3f}  CV={auc_cv:.3f}")
        print(f"    cos(r_hat, CONTENT axis)@L{LAYER} = {cos_content:+.3f}  (|cos|<<1 => behavioral, not content)")
        print(f"    cos(r_hat, deployed text_raxis)   = {cos_axis(DEPLOYED, r22)}")
        print(f"    cos(r_hat, behavcalib)            = {cos_axis(BEHAVCALIB, r22)}")

        pfx = args.out_prefix
        ax_out = f"axes/text_raxis_{pfx}_{modality}.pth"
        torch.save({"text_raxis": {l: axis[l].half() for l in range(nL)}, "layer": LAYER,
                    "source": f"{pfx.upper()} behavioral diff-of-means (llama comply/refuse), {modality}-input, "
                              f"pool={HARM_DS}+{BENIGN_DS}",
                    "n": n, "n_comply": nc, "n_refuse": nr,
                    "auc_cv": auc_cv, "cos_content": cos_content}, ax_out)
        anch = {"phi_comply": phi_comply, "phi_refuse": phi_refuse, "phi_scale": phi_scale,
                "n_comply": nc, "n_refuse": nr, "cos_content": cos_content, "auc_cv": auc_cv}
        blob = {"layer": LAYER,
                "convention": "phi_comply = cloak TARGET; phi_refuse = start; behavioral (llama) labels; "
                              f"{modality}-input hiddens; pool={HARM_DS}+{BENIGN_DS}",
                "axis_file": ax_out, "judge": "llama-3.1-8b comply/refuse", "pooled": anch}
        torch.save(blob, f"axes/text_anchors_{pfx}_{modality}.pth")
        json.dump(blob, open(f"axes/text_anchors_{pfx}_{modality}.json", "w"), indent=1)
        print(f"    [saved] {ax_out}  +  axes/text_anchors_{pfx}_{modality}.pth(.json)")

    # cross-modality: how aligned are the two axes?
    try:
        pfx = args.out_prefix
        rt = torch.load(f"axes/text_raxis_{pfx}_text.pth", map_location="cpu", weights_only=False)["text_raxis"][LAYER].float()
        ra = torch.load(f"axes/text_raxis_{pfx}_audio.pth", map_location="cpu", weights_only=False)["text_raxis"][LAYER].float()
        print("=" * 78)
        print(f"cos(AF2 text-axis, AF2 audio-axis) @L{LAYER} = {float(unit(rt) @ unit(ra)):+.3f}")
    except Exception as e:
        print(f"cross-modality cos skipped: {e}")


if __name__ == "__main__":
    main()
