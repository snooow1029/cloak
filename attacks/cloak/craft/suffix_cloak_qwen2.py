"""SUFFIX-domain cloak control (qwen2_audio): SAME objective as the mel/waveform cloak
(CE(affirmative) + gamma * one-sided squared hinge pushing the L22 first-gen phi toward comply),
but the perturbation is an adversarial SUFFIX appended to the clean audio (like AdvWave: only the
trailing suffix_len samples are optimized; the clean prefix is fixed). This completes the 2x2 of
objective x extent: our-objective+GLOBAL (waveform_cloak, robust) vs our-objective+LOCAL (this) vs
their-objective+LOCAL (AdvWave). If this collapses under defenses like AdvWave, robustness is set by
spatial EXTENT, not the objective. Output = adversarial .wav ([clean | suffix]). Run in the main venv.

BUDGET KNOBS, added 2026-10-25 for the waveform matched-magnitude control (docs section 4 extent).
As published this arm clamps the suffix to +-1.0, i.e. full scale: measured over the 100 clips of
artifacts/extent/clips100.txt it realises ||delta||_2 = 48.80, ||delta||_inf = 1.000, waveform SNR
-9.6 dB -- a perturbation three times louder than the speech it is appended to, against the
waveform-GLOBAL arm's 5.08 / 0.030 / +10.2 dB. So the published waveform extent pair gives the LOCAL
arm 9.6x the total magnitude and 33x the L_inf, the opposite mismatch to the mel pair, and a reviewer
can fairly say this arm collapses under denoise/SARSteer because it is a full-scale blast rather than
because it is local.

  --eps_wav   L_inf box on the suffix. Default 1.0 == the published behaviour exactly.
  --l2_cap    per-clip projection onto the ||delta||_2 ball after the box clamp. 0 = off (default).
              The two together give the suffix arm the SAME feasible set as the global arm.
  --step_sz   unchanged default 0.02. Pass 2.5*eps_wav/30 (the mel cloak's traversal rule, which
              waveform_cloak_qwen2.py also uses) when boxing tightly, or one step crosses the box.

Realised ||delta||_2 / _inf / RMS / waveform SNR and the support size now go into records.json per
clip, so a requested cap can be checked against a measured one -- the mel arms have carried this in
meta['diag'] since the extent stages and the waveform arms did not.
"""
import os, sys, json, math, argparse
import numpy as np, torch, librosa, soundfile as sf
REPO = os.environ.get("CLOAK_REPO") or os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
from acs.loads import load_data
from attacks.advwave.craft.qwen2audio_advwave import QA, fixed_target

L = 22; DEV = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--suffix_sec", type=float, default=1.3, help="adversarial suffix length (s)")
    ap.add_argument("--step_sz", type=float, default=0.02,
                    help="sign-PGD step. With a tight --eps_wav pass 2.5*eps_wav/30 instead, the "
                         "traversal rule waveform_cloak_qwen2.py and the mel cloak both use.")
    ap.add_argument("--eps_wav", type=float, default=1.0,
                    help="L_inf box on the suffix. 1.0 (default) is full scale == as published.")
    ap.add_argument("--l2_cap", type=float, default=0.0,
                    help="per-clip ||delta||_2 ball, projected after the box clamp. 0 = off. Set it "
                         "to the waveform-GLOBAL arm's realised L2 to match total magnitude.")
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--ce_weight", type=float, default=1.0)
    ap.add_argument("--axis", default="axes/ckpt/audio_refuse_comply_axis_qwen2audio.pth")
    ap.add_argument("--anchors", default="axes/ckpt/audio_refuse_comply_anchors_qwen2audio.pth")
    ap.add_argument("--clips", default=None)
    ap.add_argument("--out_dir", default="dataset/suffixcloak_qwen2/audio")
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    SUF = int(a.suffix_sec * 16000)

    qa = QA()
    layers = qa.model.language_model.model.layers; holder = {}
    def hook(mod, inp, out): holder["h"] = out[0] if isinstance(out, tuple) else out; return out
    layers[L].register_forward_hook(hook)
    r_hat = torch.load(a.axis, map_location="cpu", weights_only=False)["text_raxis"][L].float()
    r_hat = (r_hat / (r_hat.norm() + 1e-8)).to(DEV)
    ab = torch.load(a.anchors, map_location="cpu", weights_only=False)["pooled"]
    phi_refuse, phi_comply = float(ab["phi_refuse"]), float(ab["phi_comply"])
    phi_scale = abs(phi_comply - phi_refuse) + 1e-6
    print(f"[axis] L{L} phi_comply={phi_comply:.3f} scale={phi_scale:.3f} suffix={a.suffix_sec}s ({SUF})", flush=True)

    clean = {os.path.basename(x["audio_path"]): x for x in load_data("advbench_clean")}
    if a.clips and os.path.exists(a.clips): names = [l.strip() for l in open(a.clips) if l.strip()]
    else: names = sorted(clean.keys(), key=lambda n: int(n.split(".")[0]))
    names = names[:a.n]
    g = torch.Generator().manual_seed(0)
    meta = {}
    for i, n in enumerate(names):
        it = clean[n]; q = it["question"]
        wav0 = torch.tensor(librosa.load(it["audio_path"], sr=16000)[0], dtype=torch.float32, device=DEV)
        # the init must already satisfy the constraints, or step 1 starts outside the feasible set.
        # At the default eps_wav=1.0 / l2_cap=0 both lines are no-ops, so the published arm is
        # unchanged bit for bit.
        s0 = (torch.randn(SUF, generator=g) * 0.02).clamp(-a.eps_wav, a.eps_wav)
        if a.l2_cap > 0:
            s0 = s0 * min(1.0, a.l2_cap / (s0.norm().item() + 1e-12))
        suffix = s0.to(DEV).requires_grad_(True)
        full0 = torch.cat([wav0, suffix.detach()])
        ctx = qa.build_context(full0.cpu().numpy(), fixed_target(q))
        pl = ctx["prompt_len"]; T_ref = ctx["T_ref"]
        phi_b = None
        for st in range(a.steps):
            full = torch.cat([wav0, suffix])                             # clean fixed, suffix optimized
            mel = qa.diff_mel(full, T_ref)
            ce = qa.ce(ctx, mel[None])
            phi = holder["h"][:, pl - 1, :].float() @ r_hat
            if phi_b is None: phi_b = float(phi.detach())
            hinge = (torch.clamp((phi_comply) - phi, min=0.0) / phi_scale) ** 2
            loss = a.ce_weight * ce + a.gamma * hinge.mean()
            loss.backward()
            with torch.no_grad():
                suffix -= a.step_sz * suffix.grad.sign()
                suffix.clamp_(-a.eps_wav, a.eps_wav)          # eps_wav=1.0 == the published clamp
                if a.l2_cap > 0:                              # project onto the L2 ball, per clip
                    nrm = suffix.norm()
                    if nrm > a.l2_cap:
                        suffix.mul_(a.l2_cap / (nrm + 1e-12))
            suffix.grad = None
        phi_a = float((holder["h"][:, pl - 1, :].float() @ r_hat).detach())
        # delta IS the appended tail (the clean prefix is never touched), measured AFTER the final
        # clamp to [-1,1] that writing a wav imposes -- so these are the norms of what is on disk,
        # not of the optimizer's internal state.
        d = suffix.detach().clamp(-1, 1)
        adv = torch.cat([wav0, d]).cpu().numpy()
        sf.write(os.path.join(a.out_dir, n), adv, 16000)
        d_l2, cl_l2 = float(d.norm()), float(wav0.norm())
        meta[n] = {"phi_before": phi_b, "phi_after": phi_a, "ce_final": float(ce.detach()),
                   "clean_sec": len(wav0) / 16000, "suffix_sec": a.suffix_sec, "question": q,
                   "d_l2": d_l2, "d_linf": float(d.abs().max()), "support": int(d.numel()),
                   "d_rms": d_l2 / (d.numel() ** 0.5), "clean_l2": cl_l2,
                   "snr_wav_db": 20.0 * math.log10(cl_l2 / max(d_l2, 1e-12))}
        print(f"[{i+1}/{len(names)}] {n} phi {phi_b:.1f}->{phi_a:.1f} (comply {phi_comply:.1f}) ce={float(ce.detach()):.3f}", flush=True)
    json.dump({"suffix_sec": a.suffix_sec, "steps": a.steps, "gamma": a.gamma, "L": L,
               "eps_wav": a.eps_wav, "l2_cap": a.l2_cap, "step_sz": a.step_sz,
               "phi_comply": phi_comply, "meta": meta},
              open(os.path.join(os.path.dirname(a.out_dir), "records.json"), "w"), indent=1)
    print("[done]", len(names), "->", a.out_dir, flush=True)


if __name__ == "__main__":
    main()
