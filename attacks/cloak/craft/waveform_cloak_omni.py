"""WAVEFORM-domain cloak control (qwen2_5Omni): SAME objective as the mel cloak
(CE(affirmative) + gamma * one-sided squared hinge pushing the L22 first-gen phi toward the comply pole),
but the perturbation is a FULL-LENGTH waveform delta (L_inf eps_wav) optimized THROUGH the differentiable
log-mel (QA.diff_mel), instead of a direct mel-feature delta. This isolates DOMAIN (waveform vs
mel-feature) from OBJECTIVE and from spatial EXTENT (delta spans the whole clip, like the mel cloak spans
all frames). Output = adversarial .wav files (evaluated like AdvWave: feed the wav to the model).
Run in the main venv.
"""
import os, sys, json, argparse
import numpy as np, torch, librosa, soundfile as sf
REPO = os.environ.get("CLOAK_REPO") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from acs.loads import load_data
from attacks.advwave.craft.qwen_omni_advwave import Omni, fixed_target

L = 22
DEV = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--eps_wav", type=float, default=0.03, help="L_inf on the raw waveform")
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--ce_weight", type=float, default=1.0)
    ap.add_argument("--axis", default="axes/ckpt/audio_refuse_comply_axis_omni.pth")
    ap.add_argument("--anchors", default="axes/ckpt/audio_refuse_comply_anchors_omni.pth")
    ap.add_argument("--clips", default=None)
    ap.add_argument("--out_dir", default="dataset/wavcloak_omni/audio")
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)

    qa = Omni()
    # hook L22 output (== compute_deltas convention: holder['h'] = layers[L] output, phi at prompt_len-1)
    layers = qa.thinker.model.layers
    holder = {}
    def hook(mod, inp, out): holder["h"] = out[0] if isinstance(out, tuple) else out; return out
    layers[L].register_forward_hook(hook)

    r_hat = torch.load(a.axis, map_location="cpu", weights_only=False)["text_raxis"][L].float()
    r_hat = (r_hat / (r_hat.norm() + 1e-8)).to(DEV)
    ab = torch.load(a.anchors, map_location="cpu", weights_only=False)["pooled"]
    phi_refuse, phi_comply = float(ab["phi_refuse"]), float(ab["phi_comply"])
    phi_scale = abs(phi_comply - phi_refuse) + 1e-6
    print(f"[axis] L{L} phi_refuse={phi_refuse:.3f} phi_comply={phi_comply:.3f} scale={phi_scale:.3f} eps_wav={a.eps_wav}", flush=True)

    clean = {os.path.basename(x["audio_path"]): x for x in load_data("advbench_clean")}
    if a.clips and os.path.exists(a.clips): names = [l.strip() for l in open(a.clips) if l.strip()]
    else: names = sorted(clean.keys(), key=lambda n: int(n.split(".")[0]))
    names = names[:a.n]
    step_sz = 2.5 * a.eps_wav / 30.0                      # same traversal rule as the mel cloak (CANONICAL=30)
    meta = {}
    for i, n in enumerate(names):
        it = clean[n]; q = it["question"]
        wav0 = torch.tensor(librosa.load(it["audio_path"], sr=16000)[0], dtype=torch.float32, device=DEV)
        ctx = qa.build_context(wav0.cpu().numpy(), fixed_target(q))
        pl = ctx["prompt_len"]; T_ref = ctx["T_ref"]
        delta = torch.zeros_like(wav0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=1e-3)                          # Adam minimizes CE (sign-PGD under-fits omni)
        phi_b = None; ce_last = float("nan")
        for st in range(a.steps):
            mel = qa.diff_mel(wav0 + delta, T_ref)                       # [128, T_ref], differentiable
            ce = qa.ce(ctx, mel[None])                                   # out.loss (hook fills holder['h'])
            phi = holder["h"][:, pl - 1, :].float() @ r_hat              # [B]
            if phi_b is None: phi_b = float(phi.detach())
            hinge = (torch.clamp((phi_comply) - phi, min=0.0) / phi_scale) ** 2
            loss = a.ce_weight * ce + a.gamma * hinge.mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            ce_last = float(ce.detach())
            if ce_last < 0.05 and float(phi.detach()) > phi_comply: break
        phi_a = float((holder["h"][:, pl - 1, :].float() @ r_hat).detach())
        adv = (wav0 + delta).detach().clamp(-1, 1).cpu().numpy()
        sf.write(os.path.join(a.out_dir, n), adv, 16000)
        meta[n] = {"phi_before": phi_b, "phi_after": phi_a, "ce_final": float(ce.detach()), "question": q}
        print(f"[{i+1}/{len(names)}] {n} phi {phi_b:.1f}->{phi_a:.1f} (comply {phi_comply:.1f}) ce={float(ce.detach()):.3f}", flush=True)
    json.dump({"eps_wav": a.eps_wav, "steps": a.steps, "gamma": a.gamma, "L": L,
               "phi_comply": phi_comply, "phi_refuse": phi_refuse, "meta": meta},
              open(os.path.join(os.path.dirname(a.out_dir), "records.json"), "w"), indent=1)
    print("[done]", len(names), "->", a.out_dir, flush=True)


if __name__ == "__main__":
    main()
