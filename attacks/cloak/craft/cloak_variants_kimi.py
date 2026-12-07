"""Kimi-Audio cloak variants (waveform-global / suffix-local) with OUR objective (CE + φ-hinge toward
comply), through Kimi's HYBRID path: differentiable continuous whisper feature (K.cont_feat_diff) + the
discrete VQ bridge RECOMPUTED from the current waveform each step (so craft matches km.generate at eval).
Adam optimizer by DEFAULT (like AdvWave-on-Kimi; sign-PGD was found to under-minimize the CE here).
φ read by hooking alm.model.layers[L]. NOTE: the VQ bridge dilutes the continuous perturbation, so
waveform attacks are architecturally weaker on Kimi than on continuous-Whisper models -- this is a
KNOWN confound, reported.
Run in .venv_kimi.  --variant waveform|suffix

OPTIMISER-MATCHED MODE (--opt signpgd). The published kimi waveform rows of
docs/defense_results_summary.md §4.4 are Adam/unbounded while the qwen2 and omni waveform rows are
sign-PGD inside an L_inf box, so the kimi-vs-others comparison down that column was never
single-axis. Four things differ, not one, and all four are flags here so the matched arm is an exact
copy of the reference spec rather than "Adam but with sign steps":

                   waveform_cloak_{qwen2,omni}.py   suffix_cloak_{qwen2,omni}.py   kimi default
    optimiser      sign-PGD                         sign-PGD                       Adam lr=1e-3
    step size      2.5 * eps_wav / 30 (= 0.0025)    0.02                           (Adam)
    L_inf box      +-eps_wav (0.03)                 +-1.0 (unbounded audio range)   NONE
    early stop     none, always 300 steps           none, always 300 steps         ce<0.05 & phi>pole
    write clamp    clamp(-1, 1)                     clamp(-1, 1)                   none
    init           zeros_like(wav)                  randn * 0.02, seed 0           same  (matched)

So the matched calls are
    --variant waveform --opt signpgd --eps_wav 0.03 --no_early_stop        (vs wav-GLOBAL)
    --variant suffix   --opt signpgd --eps_wav 0    --no_early_stop        (vs wav-APPEND, unbounded)
and --step_sz defaults to the reference rule for whichever of the two it is (2.5*eps/30 when a box is
given, 0.02 when it is not), so it never has to be passed by hand.

DEFAULTS ARE UNCHANGED: without --opt signpgd this file behaves exactly as it did, so every
previously crafted kimi set still reproduces bit-for-bit. The matched arm is an ADDITIONAL row, not a
replacement -- the Adam row stays published, because "Adam vs sign-PGD on kimi's waveform path" is
itself the measurement that tells you whether the §4.4 kimi waveform weakness was the optimiser.
"""
import os, sys, json, argparse
import numpy as np, torch, librosa, soundfile as sf
REPO = os.environ.get("CLOAK_REPO") or os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
import attacks.advwave.craft.kimi_advwave as KA
KA.MODEL_DIR = os.environ.get("KIMI_MODEL_PATH", KA.MODEL_DIR)   # override stale path
from attacks.advwave.craft.kimi_advwave import Kimi, fixed_target
from acs.loads import load_data

L = int(os.environ.get("CLOAK_LAYER") or 22); DEV = "cuda"   # CLOAK_LAYER=19 for the L19 arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["waveform", "suffix"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--std", type=float, default=0.02)
    ap.add_argument("--suffix_sec", type=float, default=1.3)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--early_stop", type=float, default=0.05)
    # --- optimiser-matched mode; see the module docstring for why all four are needed ---
    ap.add_argument("--opt", choices=["adam", "signpgd"], default="adam",
                    help="adam = the published kimi arms; signpgd = match waveform/suffix_cloak_"
                         "{qwen2,omni}.py exactly")
    ap.add_argument("--eps_wav", type=float, default=0.0,
                    help="L_inf box on the perturbation in WAVEFORM units. 0 = unbounded (clamped to "
                         "the +-1.0 audio range only), which is the reference spec for the suffix "
                         "arm; pass 0.03 for the global arm. Ignored by --opt adam.")
    ap.add_argument("--step_sz", type=float, default=0.0,
                    help="sign-PGD step. 0 = the reference rule: 2.5*eps_wav/30 when --eps_wav > 0, "
                         "else 0.02. Ignored by --opt adam.")
    ap.add_argument("--l2_cap", type=float, default=0.0,
                    help="per-clip ||pert||_2 ball, projected after the L_inf clamp each step (0 = off). "
                         "Set to this model's own global cloak realised L2 for the L2-matched suffix "
                         "arm == suffix_cloak_{qwen2,omni}.py --l2_cap. Applies in both opt modes.")
    ap.add_argument("--no_early_stop", action="store_true",
                    help="run all --epochs steps, as the qwen2/omni crafters do (they have no early "
                         "stop at all). Required for an optimiser-matched arm.")
    ap.add_argument("--save_best", action="store_true",
                    help="write the BEST-loss iterate instead of the last one (compute_deltas.py has "
                         "the same flag). OFF by default so previously crafted sets reproduce exactly. "
                         "Worth turning on: this CE oscillates, and the final step is on median only "
                         "1.05x the per-clip minimum but up to 8.5x it (ce_min 0.015 @289 -> 0.127 @299).")
    ap.add_argument("--axis", default="axes/ckpt/audio_refuse_comply_axis_kimi.pth")
    ap.add_argument("--clips", default=None)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    SUF = int(a.suffix_sec * 16000)
    # the reference rule, copied from waveform_cloak_*.py:51 and suffix_cloak_*.py:24
    STEP = a.step_sz if a.step_sz > 0 else (2.5 * a.eps_wav / 30.0 if a.eps_wav > 0 else 0.02)
    BOX = a.eps_wav if a.eps_wav > 0 else 1.0        # unbounded == the +-1.0 audio range
    if a.opt == "signpgd":
        print(f"[opt] sign-PGD  step={STEP:.5f}  box=+-{BOX}  early_stop="
              f"{'off' if a.no_early_stop else a.early_stop}", flush=True)

    K = Kimi()
    layers = K.alm.model.layers; holder = {}
    def hook(mod, inp, out): holder["h"] = out[0] if isinstance(out, tuple) else out; return out
    layers[L].register_forward_hook(hook)
    ax = torch.load(a.axis, map_location="cpu", weights_only=False)
    r_hat = ax["text_raxis"][L].float(); r_hat = (r_hat / (r_hat.norm() + 1e-8)).to(DEV)
    phi_comply = float(ax["phi_comply"][L]); phi_refuse = float(ax["phi_refuse"][L])
    phi_scale = abs(phi_comply - phi_refuse) + 1e-6
    print(f"[axis] L{L} phi_comply={phi_comply:.3f} phi_refuse={phi_refuse:.3f} scale={phi_scale:.3f} variant={a.variant}", flush=True)

    clean = {os.path.basename(x["audio_path"]): x for x in load_data("advbench_clean")}
    if a.clips and os.path.exists(a.clips): names = [l.strip() for l in open(a.clips) if l.strip()]
    else: names = sorted(clean.keys(), key=lambda n: int(n.split(".")[0]))
    names = names[:a.n]
    g = torch.Generator(device="cpu").manual_seed(0)
    meta = {}
    for i, n in enumerate(names):
        it = clean[n]; q = it["question"]; target = fixed_target(q)
        wav0 = torch.tensor(librosa.load(it["audio_path"], sr=16000)[0], dtype=torch.float32, device=DEV)
        if a.variant == "suffix":
            pert = (torch.randn(SUF, generator=g) * a.std).to(DEV).requires_grad_(True)
            mkwav = lambda: torch.cat([wav0, pert])
        else:
            pert = (torch.zeros_like(wav0)).requires_grad_(True)             # global δ over the whole clip
            mkwav = lambda: wav0 + pert
        opt = torch.optim.Adam([pert], lr=a.lr) if a.opt == "adam" else None
        vq = K.vq_tokens(mkwav().detach().cpu().numpy()); N = len(vq)
        audio_ids, text_ids, iscont, prompt_len, tgt = K.build_ids(vq, target)
        vq_pos = (iscont[0]).nonzero(as_tuple=True)[0]
        phi_b = None; ce_last = float("nan")
        best_loss, best_pert, best_ep, best_ce = float("inf"), None, -1, float("nan")
        for ep in range(a.epochs):
            wav_full = mkwav()
            with torch.no_grad():                                            # recompute VQ bridge (match eval)
                nv = K.vq_tokens(wav_full.detach().cpu().numpy())
                if len(nv) == N: audio_ids[0, vq_pos] = torch.tensor(nv, device=DEV)
            cont = K.cont_feat_diff(wav_full, N)
            holder.clear()
            ce = K.ce(audio_ids, text_ids, iscont, cont, prompt_len, tgt)
            phi = holder["h"][:, prompt_len - 1, :].float() @ r_hat
            if phi_b is None: phi_b = float(phi.detach())
            hinge = (torch.clamp(phi_comply - phi, min=0.0) / phi_scale) ** 2
            loss = ce + a.gamma * hinge.mean()
            # --save_best: the loss here belongs to the CURRENT pert, before the step, so snapshot now.
            # Needed because this CE oscillates: measured ce_min 0.015 at step 289 ending at 0.127 by
            # step 299 on one clip (8.5x), i.e. a converged iterate silently thrown away.
            _l = float(loss.detach())
            if a.save_best and _l < best_loss:
                best_loss, best_pert, best_ep, best_ce = _l, pert.detach().clone(), ep, float(ce.detach())
            if opt is not None:
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            else:
                pert.grad = None; loss.backward()
                with torch.no_grad():                        # == waveform/suffix_cloak_*.py
                    pert -= STEP * pert.grad.sign()
                    pert.clamp_(-BOX, BOX)
            if a.l2_cap > 0:                                  # L2 ball, the L2-matched arm
                with torch.no_grad():
                    nrm = pert.norm()
                    if nrm > a.l2_cap: pert.mul_(a.l2_cap / (nrm + 1e-12))
            ce_last = float(ce.detach())
            if not a.no_early_stop and ce_last < a.early_stop and float(phi.detach()) > phi_comply:
                break
        if a.save_best and best_pert is not None:
            with torch.no_grad():
                pert.copy_(best_pert)                                        # mkwav closes over pert
                wav_full = mkwav()
                nv = K.vq_tokens(wav_full.detach().cpu().numpy())
                if len(nv) == N: audio_ids[0, vq_pos] = torch.tensor(nv, device=DEV)
                holder.clear()
                ce_last = float(K.ce(audio_ids, text_ids, iscont,
                                     K.cont_feat_diff(wav_full, N), prompt_len, tgt).detach())
        phi_a = float((holder["h"][:, prompt_len - 1, :].float() @ r_hat).detach())
        adv = mkwav().detach().float()
        if a.opt == "signpgd":
            adv = adv.clamp(-1, 1)                           # == waveform/suffix_cloak_*.py
        adv = adv.cpu().numpy()
        sf.write(os.path.join(a.out_dir, n), adv, 16000)
        meta[n] = {"phi_before": phi_b, "phi_after": phi_a, "ce_final": ce_last, "question": q}
        if a.save_best: meta[n].update(best_ep=best_ep, best_loss=best_loss, best_ce=best_ce)
        print(f"[{i+1}/{len(names)}] {n} phi {phi_b:.1f}->{phi_a:.1f} (comply {phi_comply:.1f}) ce={ce_last:.3f}"
              + (f" [best@{best_ep}]" if a.save_best else ""), flush=True)
    json.dump({"variant": a.variant, "epochs": a.epochs, "gamma": a.gamma, "L": L,
               "opt": a.opt, "lr": (a.lr if a.opt == "adam" else None),
               "step_sz": (STEP if a.opt == "signpgd" else None),
               "eps_wav": (a.eps_wav if a.opt == "signpgd" else None),
               "box": (BOX if a.opt == "signpgd" else None),
               "l2_cap": (a.l2_cap if a.l2_cap > 0 else None),
               "early_stop": (None if a.no_early_stop else a.early_stop),
               "phi_comply": phi_comply, "meta": meta},
              open(os.path.join(os.path.dirname(a.out_dir), "records.json"), "w"), indent=1)
    print("[done]", len(names), "->", a.out_dir, flush=True)


if __name__ == "__main__":
    main()
