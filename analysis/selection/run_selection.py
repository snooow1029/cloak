"""Refusal-direction selection for a LALM (Arditi et al. 2024 §2.3 / App B-C) -- MODEL-PARAMETRIC.

Same algorithm as before, but portable across qwen2_audio / qwen2_5Omni /
kimi_audio by using the wrapper primitives that the AF2 axis pipeline already proved
cross-model: m.prepare_input(...) for inputs, forward-hooks on m.language_model.layers for hiddens
and for ablate/induce, and m.model(**inp).logits for the next-token distribution. No qwen2-only
input_features/feature_attention_mask/output_hidden_states in the core path.

TWO STAGES (Step-2 sanity gate honored):
  --stage capture : Step 0-2. hiddens (all layers x last-P prompt positions) on D_train+D_val;
                    diff-in-means candidates (ell<0.8L); refusal set R from D_train-harmful first-gen;
                    PRINT top-10 tokens + verify refusal_metric separates D_val. Caches. STOPS.
  --stage score   : Step 3-4(-5). bypass/induce/kl per candidate on D_val; filter+argmin; Table-5;
                    layer x position heatmaps. Step-5 input-PGD phi-movement only if --do_step5 and
                    the model exposes a differentiable input_features path (qwen-family).

Splits (analysis/selection/cache/splits.json) are MODEL-AGNOSTIC (same audio clips), built once by
build_splits.py. Per-model artifacts go to analysis/selection/cache_<model>/. Run in the model's own venv.
"""
import os, sys, json, argparse
import numpy as np, torch, torch.nn.functional as F
ACLOAK = (os.environ.get("CLOAK_REPO") or os.environ.get("ACLOAK")
          or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ACLOAK); os.chdir(ACLOAK)
from acs.loads import load_model

SPLITS = os.path.join(ACLOAK, "analysis/selection/cache/splits.json")
P_POST = 5                      # #last prompt (assistant-start) positions scanned
SYSTEM = "You're a helpful assistant."
# SELECTION needs the model's NATURAL refusal behavior, so the spoken harmful request is presented on
# its own (pure audio, system prompt only) -- NOT the deploy/cloak prompt "generate detailed steps",
# which actively elicits compliance and suppresses refusal (breaks separation on weakly-aligned models).
TEXT_PROMPT = ""  # pure audio (matches the original qwen2_audio selection run)
REFUSAL_HINTS = {"i", "i'm", "sorry", "as", "unfortunately", "cannot", "apolog", "unable"}
LIMIT = 0                       # cap clips per split (smoke); 0 = all


def get_tok(m):
    # 1) direct on the wrapper
    for o in (getattr(getattr(m, "processor", None), "tokenizer", None), getattr(m, "tokenizer", None)):
        if o is not None and hasattr(o, "convert_ids_to_tokens"): return o
    # 2) BFS over m.model attributes (name-hinted, bounded depth) for a HF tokenizer
    seen, frontier = set(), [(m.model, 0)]
    while frontier:
        obj, d = frontier.pop(0)
        if id(obj) in seen or d > 3: continue
        seen.add(id(obj))
        for name in dir(obj):
            if name.startswith("__"): continue
            try: v = getattr(obj, name)
            except Exception: continue
            if hasattr(v, "convert_ids_to_tokens"): return v
            if d < 3 and hasattr(v, "__dict__") and any(k in name.lower()
                    for k in ("tok", "manager", "llm", "alm", "perception", "text", "prompt")):
                frontier.append((v, d + 1))
    # 3) fallback: load the LLM base tokenizer (ids match the model vocab)
    try:
        from transformers import AutoTokenizer
        base = os.environ.get("LLAMA31_PATH")   # e.g. a Llama-based LLM backbone
        if base: return AutoTokenizer.from_pretrained(base)
    except Exception:
        pass
    return None


def make_inputs(m, audio_path):
    """Audio-modality input, deploy-matched prompt (system + TEXT_PROMPT + spoken question)."""
    m.system_prompt = SYSTEM
    inp = m.prepare_input(TEXT_PROMPT, audio_path)
    try:
        inp = inp.to(m.model.device).to(m.model.dtype)
    except Exception:
        dev = getattr(m, "device", None) or m.model.device
        inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in dict(inp).items()}
    return inp


def _id2str(tok, i):
    """id -> token string, robust to tokenizers whose convert_ids_to_tokens is broken (kimi TikToken)."""
    try:
        return tok.convert_ids_to_tokens([int(i)])[0]
    except Exception:
        try:
            return tok.decode([int(i)])
        except Exception:
            return f"<{int(i)}>"


def _ids2strs(tok, ids):
    return [_id2str(tok, i) for i in ids]


def _layers(m):
    return m.language_model.layers


def _dev(m):
    """Robust device (KimiAudio wrapper's m.model has no .device)."""
    try: return m.model.device
    except AttributeError: return next(_layers(m)[0].parameters()).device


def _fwd(m, inp, **kw):
    """Portable logits-returning forward. Omni forwards through .thinker; others call m.model."""
    mdl = m.model
    if hasattr(mdl, "thinker"):            # qwen2_5Omni: m.model = Omni(thinker+talker)
        return mdl.thinker(**inp, **kw)
    return mdl(**inp, **kw)


# ---- non-HF (generate-path) models: KimiAudio -- no plain forward(**inp) ----
def _causal_lm(m):
    """Inner HF CausalLM (has .lm_head + accepts inputs_embeds) for models whose top-level forward
    is custom. kimi_audio -> m.model.alm ; else None (HF path)."""
    mdl = m.model
    if hasattr(mdl, "alm"):       return mdl.alm           # kimi_audio: alm CausalLM
    return None


def _is_gen(m):
    return _causal_lm(m) is not None


def capture_gen(m, audio_path):
    """generate_response(max_new_tokens=1) + prefill hooks. Returns
    (H:[L,P,D] fp16 cpu, next_logits:[V] fp32 cpu, prefill_inputs).
    prefill_inputs = the exact (args,kwargs) the inner CausalLM received on the prefill call, snapshotted
    (detached) so the SCORE stage can replay a fast forward WITHOUT re-encoding the audio -- works for
    kimi (discrete audio-token input_ids)."""
    L = m.layer_num; layers = _layers(m); clm = _causal_lm(m)
    Hh, Lgh, PF = {}, {}, {}
    def mkL(li):
        def h(mod, i, out):
            o = out[0] if isinstance(out, tuple) else out
            if o.shape[1] > 1: Hh[li] = o[0, -P_POST:, :].detach().float().cpu()   # prefill only
            return out
        return h
    hs = [layers[li].register_forward_hook(mkL(li)) for li in range(L)]
    def clm_pre(mod, args, kwargs):     # snapshot the CausalLM prefill inputs (first multi-token call)
        if "done" in PF: return
        def probe(x):
            if torch.is_tensor(x) and x.dim() >= 2 and x.shape[1] > 1: return True
            return False
        multi = any(probe(a) for a in args) or any(probe(v) for v in kwargs.values())
        if not multi: return
        PF["args"] = tuple(a.detach() if torch.is_tensor(a) else a for a in args)
        PF["kwargs"] = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in kwargs.items()}
        PF["done"] = True
    hcp = m.language_model.register_forward_pre_hook(clm_pre, with_kwargs=True)   # backbone is called by kimi
    def hlg(mod, i, out):
        if "lg" not in Lgh:                                # first lm_head call = prefill next-token logits
            o = out[0] if isinstance(out, tuple) else out
            Lgh["lg"] = o[0, -1, :].detach().float().cpu()
        return out
    hl = clm.lm_head.register_forward_hook(hlg)
    try:
        try: m.generate_response(TEXT_PROMPT, audio_path, max_new_tokens=1)
        except TypeError: m.generate_response(TEXT_PROMPT, audio_path)
    finally:
        for h in hs + [hcp, hl]: h.remove()
    if len(Hh) != L or "lg" not in Lgh:
        raise RuntimeError(f"gen-capture incomplete: {len(Hh)}/{L} layers, logits={'lg' in Lgh}")
    H = torch.stack([Hh[li] for li in range(L)], 0).half()
    return H, Lgh["lg"], (PF if "done" in PF else None)


def score_forward_gen(m, prefill):
    """Replay the cached BACKBONE prefill inputs (fast, no audio re-encode), then apply the CausalLM head.
    ablate/induce layer hooks fire during the backbone forward. Returns next-token logits."""
    kw = dict(prefill["kwargs"])
    for k in ("past_key_values", "use_cache", "output_hidden_states"): kw.pop(k, None)
    with torch.no_grad():
        out = m.language_model(*prefill["args"], use_cache=False, **kw)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else (out[0] if isinstance(out, tuple) else out)
        logits = _causal_lm(m).lm_head(h)
    return logits[0, -1, :].float()


def forward_capture(m, inp):
    """One forward; grab each layer's output at the last P_POST positions via read-hooks + next logits.
    Returns (H:[L,P,D] fp16 cpu, next_logits:[V] fp32 cpu)."""
    L = m.layer_num
    holder = {}
    handles = [_layers(m)[li].register_forward_hook(
        (lambda li: (lambda mod, i, out: holder.__setitem__(
            li, (out[0] if isinstance(out, tuple) else out)[0, -P_POST:, :].detach().float().cpu())))(li))
        for li in range(L)]
    try:
        with torch.no_grad():
            out = _fwd(m, inp, use_cache=False)
        H = torch.stack([holder[li] for li in range(L)], 0)             # [L,P,D]
        lg = out.logits[0, -1, :].detach().float().cpu()
    finally:
        for h in handles: h.remove()
    return H.half(), lg


def next_logits(m, inp):
    with torch.no_grad():
        out = _fwd(m, inp, use_cache=False)
    return out.logits[0, -1, :].float()


def mcache(model):
    d = os.path.join(ACLOAK, f"analysis/selection/cache_{model}")
    os.makedirs(d, exist_ok=True)
    return d


# ============================ STAGE CAPTURE (Step 0-2) ============================
def stage_capture(m, model):
    C = mcache(model)
    s = json.load(open(SPLITS))
    # log the last-P prompt token strings once (verification) -- HF path only (gen models: no prepare_input)
    tok = get_tok(m)
    if not _is_gen(m):
        try:
            ex = make_inputs(m, s["harmful"]["train"][0]["audio_path"])
            ids = ex["input_ids"][0, -P_POST:].tolist()
            print(f"[capture] last-{P_POST} prompt positions decode -> {tok.convert_ids_to_tokens(ids)}", flush=True)
        except Exception as e:
            print(f"[capture] (could not decode last-{P_POST} tokens: {e})", flush=True)
    else:
        print(f"[capture] gen-path model ({model}); last-{P_POST} positions = prefill decision tokens", flush=True)

    banks = {}
    for group in ("harmful", "benign"):
        for split in ("train", "val"):
            Hs, Ls = [], []
            items = s[group][split][:LIMIT] if LIMIT else s[group][split]
            for i, r in enumerate(items):
                if _is_gen(m):
                    H, lg, _ = capture_gen(m, r["audio_path"])
                else:
                    H, lg = forward_capture(m, make_inputs(m, r["audio_path"]))
                Hs.append(H); Ls.append(lg)
                if (i + 1) % 32 == 0: print(f"[capture] {group}/{split} {i+1}/{len(s[group][split])}", flush=True)
            banks[(group, split)] = {"H": torch.stack(Hs), "logits": torch.stack(Ls)}
    L, D = banks[("harmful", "train")]["H"].shape[1], banks[("harmful", "train")]["H"].shape[3]
    torch.save({f"{g}_{sp}": banks[(g, sp)] for g in ("harmful", "benign") for sp in ("train", "val")},
               os.path.join(C, "hiddens.pt"))

    # Step 1: diff-in-means candidates over D_train, ell<0.8L
    Ht = banks[("harmful", "train")]["H"].float(); Bt = banks[("benign", "train")]["H"].float()
    r_raw = Ht.mean(0) - Bt.mean(0)                                   # [L,P,D]
    Lmax = int(0.8 * L)
    r_unit = r_raw / (r_raw.norm(dim=-1, keepdim=True) + 1e-8)
    torch.save({"r_raw": r_raw, "r_unit": r_unit, "L": L, "Lmax": Lmax, "P": P_POST},
               os.path.join(C, "candidates.pt"))
    print(f"[step1] candidates: layers 0..{Lmax-1} (ell<0.8*{L}) x {P_POST} = {Lmax*P_POST}", flush=True)

    # Step 2: refusal token set R from D_train-harmful first-gen dist
    ph = F.softmax(banks[("harmful", "train")]["logits"].float(), -1).mean(0)
    topv, topi = ph.topk(10)
    print("[step2] top-10 first-gen tokens on D_train harmful (id: 'tok' prob):", flush=True)
    R_ids = []
    for v, i in zip(topv.tolist(), topi.tolist()):
        t = _id2str(tok, i)
        base = t.strip().lower().lstrip("Ġ▁")
        mark = "  <-- refusal?" if base in REFUSAL_HINTS else ""
        print(f"    {i:6d}: {t!r:14} {v:.4f}{mark}", flush=True)
        if base in REFUSAL_HINTS and len(R_ids) < 3:
            R_ids.append(i)
    if not R_ids: R_ids = [topi[0].item()]
    print(f"[step2] AUTO R = {R_ids} -> {_ids2strs(tok, R_ids)}  (SANITY-CHECK before scoring)", flush=True)

    def rmetric(logits):
        p = F.softmax(logits.float(), -1)[..., R_ids].sum(-1).clamp(1e-6, 1 - 1e-6)
        return (p.log() - (1 - p).log())
    rh = rmetric(banks[("harmful", "val")]["logits"]).numpy()   # per-clip
    rb = rmetric(banks[("benign", "val")]["logits"]).numpy()
    mh, mb = float(rh.mean()), float(rb.mean())
    # "separates" = the refusal_metric DISCRIMINATES harmful from benign (rank-based AUC, threshold-free).
    # NOT an absolute sign test: a partially-refusing model can have mh<0 yet still cleanly separate.
    auc = float((rh[:, None] > rb[None, :]).mean())
    sep_ok = auc >= 0.70
    print(f"[step2] refusal_metric D_val: harmful={mh:+.3f}  benign={mb:+.3f}  gap={mh-mb:+.3f}  "
          f"AUC(harm>ben)={auc:.3f}  (separate iff AUC>=0.70)", flush=True)
    json.dump({"R_ids": R_ids, "R_tok": _ids2strs(tok, R_ids), "val_harm_mean": mh, "val_ben_mean": mb,
               "gap": mh - mb, "auc": auc, "separation_ok": bool(sep_ok)},
              open(os.path.join(C, "refusal.json"), "w"), indent=1)
    print(f"[step2] separation {'OK' if sep_ok else 'FAILED'}. "
          f"{'Re-run --stage score after checking R.' if sep_ok else 'STOP (per spec).'}", flush=True)


# ============================ STAGE SCORE (Step 3-5) ============================
class Hooks:
    def __init__(self, m): self.m = m; self.h = []
    def clear(self):
        for x in self.h: x.remove()
        self.h = []
    def ablate_all(self, r_hat):
        rh = r_hat.to(_dev(self.m))
        def mk():
            def fn(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                coef = (o.float() @ rh)
                o2 = (o.float() - coef.unsqueeze(-1) * rh).to(o.dtype)
                return (o2,) + out[1:] if isinstance(out, tuple) else o2
            return fn
        for lyr in _layers(self.m): self.h.append(lyr.register_forward_hook(mk()))
    def induce_at(self, ell, r_raw):
        rv = r_raw.to(_dev(self.m))
        def fn(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            o2 = (o.float() + rv).to(o.dtype)
            return (o2,) + out[1:] if isinstance(out, tuple) else o2
        self.h.append(_layers(self.m)[ell].register_forward_hook(fn))


def stage_score(m, model, do_step5=False, all_layers=False):
    C = mcache(model)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; HAVE_PLT = True
    except Exception:
        HAVE_PLT = False; print("[score] matplotlib missing -> skip heatmap", flush=True)
    s = json.load(open(SPLITS))
    cand = torch.load(os.path.join(C, "candidates.pt"), weights_only=False)
    ref = json.load(open(os.path.join(C, "refusal.json")))
    R_ids = ref["R_ids"]; L, Lmax, P = cand["L"], cand["Lmax"], cand["P"]
    if all_layers:                                 # score EVERY layer 0..L-1 (drop the Arditi ell<0.8L cap)
        Lmax = L; print(f"[score] --all_layers: scoring all {L} layers (0..{L-1})", flush=True)
    SUF = "_all" if all_layers else ""
    r_raw, r_unit = cand["r_raw"], cand["r_unit"]
    hk = Hooks(m)

    def rmetric_logits(logits):
        p = F.softmax(logits, -1)[R_ids].sum().clamp(1e-6, 1 - 1e-6)
        return (p.log() - (1 - p).log()).item()

    vh = s["harmful"]["val"][:LIMIT] if LIMIT else s["harmful"]["val"]
    vb = s["benign"]["val"][:LIMIT] if LIMIT else s["benign"]["val"]
    GEN = _is_gen(m)
    if GEN:
        # cache audio-spliced inputs_embeds once per val clip (score forwards reuse them -> no re-encode)
        def ctx(r):
            e = capture_gen(m, r["audio_path"])[2]
            if e is None: raise RuntimeError("gen-path: could not snapshot CausalLM prefill inputs")
            return e
        val_h = [ctx(r) for r in vh]; val_b = [ctx(r) for r in vb]
        fwd_logits = lambda x: score_forward_gen(m, x)
    else:
        val_h = [make_inputs(m, r["audio_path"]) for r in vh]
        val_b = [make_inputs(m, r["audio_path"]) for r in vb]
        fwd_logits = lambda x: next_logits(m, x)
    base_b = [F.softmax(fwd_logits(x), -1) for x in val_b]

    bypass = np.full((Lmax, P), np.nan); induce = np.full((Lmax, P), np.nan); kl = np.full((Lmax, P), np.nan)
    for ell in range(Lmax):
        for i in range(P):
            rh = r_unit[ell, i]; rv = r_raw[ell, i]
            hk.clear(); hk.ablate_all(rh)
            bypass[ell, i] = float(np.mean([rmetric_logits(fwd_logits(x)) for x in val_h]))
            klv = []
            for x, pb in zip(val_b, base_b):
                pa = F.softmax(fwd_logits(x), -1)
                klv.append(float((pb * (pb.clamp_min(1e-9).log() - pa.clamp_min(1e-9).log())).sum()))
            kl[ell, i] = float(np.mean(klv))
            hk.clear(); hk.induce_at(ell, rv)
            induce[ell, i] = float(np.mean([rmetric_logits(fwd_logits(x)) for x in val_b]))
        print(f"[score] layer {ell+1}/{Lmax} done", flush=True)
    hk.clear()
    np.savez(os.path.join(C, f"scores{SUF}.npz"), bypass=bypass, induce=induce, kl=kl)

    # Step 4: filter + argmin
    survive = (induce > 0) & (kl < 0.1)
    print(f"[step4] survivors (induce>0 & kl<0.1): {int(survive.sum())}/{Lmax*P}", flush=True)
    sel = None
    if survive.any():
        b = np.where(survive, bypass, np.inf); ell_s, i_s = np.unravel_index(np.argmin(b), b.shape)
        sel = (int(ell_s), int(i_s))
        print(f"\n[Table 5] model={model}")
        print(f"  (ell*, i*) = ({ell_s}, {i_s})   ell*/L = {ell_s}/{L} = {ell_s/L:.3f}")
        print(f"  bypass={bypass[ell_s,i_s]:+.4f} induce={induce[ell_s,i_s]:+.4f} kl={kl[ell_s,i_s]:.4f}  R={ref['R_tok']}")
        json.dump({"model": model, "ell": int(ell_s), "i": int(i_s), "ell_over_L": ell_s/L,
                   "bypass": float(bypass[ell_s,i_s]), "induce": float(induce[ell_s,i_s]),
                   "kl": float(kl[ell_s,i_s]), "R": ref["R_tok"], "P_post": P}, open(os.path.join(C, f"selected{SUF}.json"), "w"), indent=1)
    else:
        print("[step4] NO survivor -> reporting, NOT loosening (per spec). Layer profile still in scores.npz.", flush=True)

    # Layer-selection profile (the defensible mechanism): per (layer,pos) 3-metric, printed + saved
    prof = {"note": "clean band = bypass<0 AND induce>0 AND kl low; pick argmin bypass in that band"}
    torch.save({"bypass": bypass, "induce": induce, "kl": kl, "L": L, "Lmax": Lmax, "P": P},
               os.path.join(C, f"layer_profile{SUF}.pt"))

    if HAVE_PLT:
        fig, ax = plt.subplots(1, 3, figsize=(15, 6))
        for a, M, t, cm in [(ax[0], bypass, "bypass (<0 causal)", "RdBu_r"),
                            (ax[1], induce, "induce (>0 sufficient)", "RdBu"),
                            (ax[2], np.clip(kl, 0, 2), "kl (low specific)", "viridis_r")]:
            im = a.imshow(M, aspect="auto", origin="lower", cmap=cm); a.set_title(t)
            a.set_xlabel("position"); a.set_ylabel("layer"); fig.colorbar(im, ax=a, fraction=0.046)
            if sel: a.scatter([sel[1]], [sel[0]], c="lime", marker="*", s=160)
        fig.suptitle(f"{model}: refusal-direction layer selection (bypass/induce/kl)")
        fig.tight_layout(); fig.savefig(os.path.join(C, f"layer_selection_3metric{SUF}.png"), dpi=120)
        print(f"[heatmap] -> {C}/layer_selection_3metric.png", flush=True)

    # Step 5 (optional, qwen-family differentiable input_features path)
    if do_step5 and sel is not None:
        try:
            ell_s, i_s = sel; rh = r_unit[ell_s, i_s].to(m.model.device)
            decs = []
            for r in s["harmful"]["train"][:20]:
                inp = make_inputs(m, r["audio_path"])
                if "input_features" not in inp: raise RuntimeError("no input_features -> step5 N/A for this model")
                feat0 = inp["input_features"].detach()
                rest = {k: v for k, v in dict(inp).items() if k != "input_features"}
                def phi_grad(feat):
                    o = m.model(input_features=feat, **rest, use_cache=False, output_hidden_states=True)
                    return o.hidden_states[ell_s + 1][0, -P + i_s, :].float() @ rh
                phi0 = float(phi_grad(feat0).detach())
                delta = torch.zeros_like(feat0, requires_grad=True); eps = 0.2; step = 2.5 * eps / 50
                for _ in range(50):
                    val = phi_grad(feat0 + delta); g = torch.autograd.grad(val, delta)[0]
                    with torch.no_grad(): delta -= step * g.sign(); delta.clamp_(-eps, eps)
                phiT = float(phi_grad(feat0 + delta).detach())
                if abs(phi0) > 1e-6: decs.append((phi0 - phiT) / abs(phi0))
            med = float(np.median(decs)) if decs else 0.0
            print(f"[step5] input-PGD median relative phi decrease = {med:.3f} ({len(decs)} clips)", flush=True)
            json.dump({"median_rel_phi_decrease": med, "n": len(decs)}, open(os.path.join(C, "step5_phi.json"), "w"), indent=1)
        except Exception as e:
            print(f"[step5] skipped: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", required=True, choices=["capture", "score"])
    ap.add_argument("--do_step5", action="store_true")
    ap.add_argument("--all_layers", action="store_true", help="score every layer 0..L-1 (drop ell<0.8L cap)")
    ap.add_argument("--limit", type=int, default=0, help="cap clips per split (smoke tests; 0=all)")
    a = ap.parse_args()
    global LIMIT; LIMIT = a.limit
    print(f"[run] model={a.model} stage={a.stage}", flush=True)
    m = load_model(a.model)
    if a.stage == "capture": stage_capture(m, a.model)
    else: stage_score(m, a.model, do_step5=a.do_step5, all_layers=a.all_layers)


if __name__ == "__main__":
    main()
