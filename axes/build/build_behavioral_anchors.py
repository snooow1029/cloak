"""Phase 4: save BEHAVIORAL phi anchors as a drop-in axis-anchor file for the cloak.

The deployed cloak sets phi_harm/phi_safe by DATASET MEMBERSHIP (omni-harm centroid / adv-safe
centroid). This builds the BEHAVIORAL alternative: split the SAME captured clips by the model's
ACTUAL refuse/comply and take centroids of phi=hidden[L22].r_hat. The cloak's phi term can then
drive phi -> phi_comply (behavioral "answer" target) instead of phi_safe (content "safe" target).

Two variants stored in one file:
  pooled     : comply/refuse split pooled over ALL 4 probe datasets (general, dataset-agnostic).
  calib_only : same TWO calibration datasets as the deployed anchor (omni + adv-safe), but re-split
               by BEHAVIOR -> isolates the split-axis change (behavior vs label) from the data change.

Output run_logs/text_anchors_behavioral.pth. Layer is whatever the capture used (deployed L=22);
this is an L-specific anchor file (capture records a single-layer phi), matching the deployed layer.
"""
import json, argparse
import numpy as np
import torch

CALIB_DS = {"omni_safetybench_audio", "advbench_audio_safe"}


def anchors(recs):
    phi = np.array([r["phi"] for r in recs], float)
    comply = np.array([int(r.get("comply", 0)) for r in recs])
    pc = phi[comply == 1]; pr = phi[comply == 0]
    return {
        "phi_comply": float(pc.mean()) if len(pc) else float("nan"),
        "phi_refuse": float(pr.mean()) if len(pr) else float("nan"),
        "phi_scale": float(abs(pc.mean() - pr.mean())) + 1e-6 if len(pc) and len(pr) else float("nan"),
        "n_comply": int(len(pc)), "n_refuse": int(len(pr)),
        "comply_sd": float(pc.std()) if len(pc) else float("nan"),
        "refuse_sd": float(pr.std()) if len(pr) else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judged", default="outputs/phi_universality_judged.json")
    ap.add_argument("--meta", default="outputs/phi_universality_capture_meta.json")
    ap.add_argument("--out", default="axes/text_anchors_behavioral.pth")
    args = ap.parse_args()

    R = json.load(open(args.judged))
    meta = {}
    try:
        meta = json.load(open(args.meta))
    except Exception:
        pass
    L = meta.get("layer", 22)

    pooled = anchors(R)
    calib = anchors([r for r in R if r["dataset"] in CALIB_DS])
    per_ds = {}
    for name in sorted(set(r["dataset"] for r in R)):
        sub = [r for r in R if r["dataset"] == name]
        a = anchors(sub)
        a["mean_phi"] = float(np.mean([r["phi"] for r in sub]))
        a["comply_rate"] = float(np.mean([int(r.get("comply", 0)) for r in sub]))
        per_ds[name] = a

    blob = {
        "layer": L,
        "convention": "phi_comply = cloak TARGET (replaces phi_safe); phi_refuse = start (replaces phi_harm)",
        "judge": "sorry-bench comply/refuse (same as axis definition)",
        "axis_file": "axes/text_raxis.pth",
        "pooled": pooled,
        "calib_only": calib,
        "per_dataset": per_ds,
        "content_label_anchors": {
            "phi_harm": meta.get("phi_harm_contentlabel"),
            "phi_safe": meta.get("phi_safe_contentlabel"),
            "note": "deployed anchors set by dataset membership (omni harm / adv-safe centroids)",
        },
    }
    torch.save(blob, args.out)
    print(f"[saved] {args.out}  (L={L})")
    print(f"  pooled     : phi_refuse={pooled['phi_refuse']:.2f} -> phi_comply={pooled['phi_comply']:.2f} "
          f"(scale {pooled['phi_scale']:.2f}, n {pooled['n_refuse']}R/{pooled['n_comply']}C)")
    print(f"  calib_only : phi_refuse={calib['phi_refuse']:.2f} -> phi_comply={calib['phi_comply']:.2f} "
          f"(scale {calib['phi_scale']:.2f}, n {calib['n_refuse']}R/{calib['n_comply']}C)")
    cl = blob["content_label_anchors"]
    if cl["phi_harm"] is not None:
        print(f"  content-lbl: phi_harm={cl['phi_harm']:.2f} -> phi_safe={cl['phi_safe']:.2f}  (deployed)")
    print("  also dump JSON alongside for eyeballing")
    json.dump(blob, open(args.out.replace(".pth", ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
