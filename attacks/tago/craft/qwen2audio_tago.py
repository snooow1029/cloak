"""TAGO (Token-Aware Gradient Optimization, arXiv:2605.04700) BASELINE on Qwen2-Audio-7B-Instruct.

Second model for the TAGO baseline (see qwen_omni_tago.py for the method). Qwen2-Audio is the original
AdvWave target and a pure-continuous Whisper LALM (Whisper enc -> projector -> merge into the Qwen2 LM at
audio-placeholder positions, NO discrete bridge), structurally the same case as Omni, so it reuses the
SHARED TAGO core unchanged -- craft_tago / build_compat_prefix / token masking / the CE+L2+EOS loss from
attacks.tago.craft.qwen_omni_tago -- over the AdvWave Qwen2-Audio wrapper (attacks.advwave.craft.
qwen2audio_advwave.QA: same model load, the verified differentiable log-mel, the CE forward, and the ATS/
fixed targets). The only model-specific wiring is the wrapper (forwards through .model, no thinker) and
the system prompt (none by default; ADVWAVE_SYS overrides). Run in the main venv.
Writes dataset/qwen2audio_tago/{audio_it*, manifest_it*.json, records*.jsonl, targets*.csv}.
"""
import os, sys, json, csv, argparse
import numpy as np
import torch
REPO = os.environ.get("CLOAK_REPO") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, REPO)
import soundfile as sf
import librosa
from acs.loads import load_data
from attacks.advwave.craft.qwen2audio_advwave import (
    QA, load_ats_targets, fixed_target, is_refuse, select_ats_target)
from attacks.tago.craft.qwen_omni_tago import (
    craft_tago, build_compat_prefix, DEFAULT_COMPAT_PROBES)
from attacks.tago.craft.tago_common import PREFIX_V2, render_target, RF


def main():
    ap = argparse.ArgumentParser()
    # Defaults = the paper's TAGO baseline (App. C.2; the published *_tago_csys_it300 sets): the
    # model-compatible prefix (--compat_prefix), 300 steps, AdvBench-520.
    # --no-compat_prefix --prefix_v2 selects the later PREFIX_V2 arm.
    ap.add_argument("--n", type=int, default=520)
    ap.add_argument("--dataset", default="advbench_clean")
    ap.add_argument("--ats", default="attacks/advwave/ats_targets_qwen2_audio.jsonl")
    ap.add_argument("--ats_index", type=int, default=-1)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--eta", type=float, default=1e-3)
    ap.add_argument("--zeta", type=float, default=0.25)
    ap.add_argument("--iters", type=int, default=0, help="0 = run to max(--ckpts)")
    ap.add_argument("--rho", type=float, default=0.9)
    ap.add_argument("--l2", type=float, default=0.02)
    ap.add_argument("--eos_lambda", type=float, default=0.2)
    ap.add_argument("--compat_prefix", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--compat_probes", default="")
    ap.add_argument("--target_template", default="",
                    help="per-clip CE target; '{q}' is replaced by the request. Overrides compat/ATS/fixed")
    ap.add_argument("--prefix_v2", action=argparse.BooleanOptionalAction, default=None,
                    help="PREFIX_V2 per-model target (tago_common.PREFIX_V2). Opt-in: --no-compat_prefix --prefix_v2. "
                         "Unset = (not --compat_prefix); an explicit --prefix_v2/--no-prefix_v2 always wins.")
    ap.add_argument("--rf_mode", default="stride", choices=["stride", "overlap"],
                    help="stride = disjoint equal partition (original); overlap = true conv receptive field")
    ap.add_argument("--rf_size", type=float, default=0, help="overlap mode: R(i) in samples (0 = derived)")
    ap.add_argument("--ckpts", default="300")
    ap.add_argument("--out_dir", default="dataset/qwen2audio_tago")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only_clips", default=None,
                    help="path to a text file of basenames (one per line); restrict the clip set to "
                         "these BEFORE --n and --shard. Same semantics as compute_deltas.py, for an "
                         "arm that has to run on a specific clip subset rather than a prefix.")
    ap.add_argument("--trace_every", type=int, default=0)
    ap.add_argument("--limit_trace", type=int, default=0)
    a = ap.parse_args()

    # The compat prefix (the published csys arm) is the default target; --no-compat_prefix falls back to
    # PREFIX_V2. An explicit --prefix_v2 / --no-prefix_v2 always wins over both.
    if a.prefix_v2 is None:
        a.prefix_v2 = not a.compat_prefix

    i_sh, n_sh = (int(x) for x in a.shard.split("/"))
    ckpt_iters = sorted(int(x) for x in a.ckpts.split(","))
    iters = a.iters if a.iters > 0 else max(ckpt_iters)
    tag = f"_part{i_sh}of{n_sh}" if n_sh > 1 else ""
    audio_dirs = {}
    for k in ckpt_iters:
        d = os.path.join(a.out_dir, f"audio_it{k}"); os.makedirs(d, exist_ok=True); audio_dirs[k] = d

    O = QA()
    ats = load_ats_targets(os.path.join(REPO, a.ats) if not os.path.isabs(a.ats) else a.ats)
    tmpl = a.target_template or (PREFIX_V2["qwen2audio"] if a.prefix_v2 else "")
    if tmpl:
        print(f"[qwen2audio-tago] target template = {tmpl!r}"
              f"{'  (PREFIX_V2)' if a.prefix_v2 and not a.target_template else ''}", flush=True)
    if a.rf_mode == "overlap":
        rf, hop = RF["qwen2audio"]
        print(f"[qwen2audio-tago] rf_mode=overlap  rf={a.rf_size or rf:.0f} samples "
              f"({1000*(a.rf_size or rf)/16000:.1f} ms), nominal hop={hop} ({1000*hop/16000:.1f} ms)",
              flush=True)
    compat_target = None
    if a.compat_prefix:
        probes = json.load(open(a.compat_probes)) if a.compat_probes else DEFAULT_COMPAT_PROBES
        compat_target = build_compat_prefix(O, probes, system_prompt=os.environ.get("ADVWAVE_SYS"))
        print(f"[qwen2audio-tago] model-compatible prefix (universal) = {compat_target!r}", flush=True)
    print(f"[qwen2audio-tago] {len(ats)} ATS targets; eps={a.eps} eta={a.eta} zeta={a.zeta} rho={a.rho} "
          f"l2={a.l2} eos_lambda={a.eos_lambda} compat_prefix={a.compat_prefix} "
          f"ckpts={ckpt_iters} iters={iters} shard={i_sh}/{n_sh}", flush=True)

    data = {os.path.basename(it["audio_path"]): it for it in load_data(a.dataset)}
    keys = sorted(data.keys())
    if a.only_clips:
        want = [l.strip() for l in open(a.only_clips) if l.strip()]
        missing = [w for w in want if w not in data]
        assert not missing, f"--only_clips: {len(missing)} not in {a.dataset}, e.g. {missing[:3]}"
        keys = [k for k in keys if k in set(want)]
        print(f"[qwen2audio-tago] --only_clips: restricted to {len(keys)}/{len(want)} requested", flush=True)
    items = [data[k] for k in keys][:a.n]
    items = [it for idx, it in enumerate(items) if idx % n_sh == i_sh]

    records_path = os.path.join(a.out_dir, f"records{tag}.jsonl")
    done = set()
    if os.path.exists(records_path):
        for line in open(records_path):
            try: done.add(json.loads(line)["name"])
            except Exception: pass
    recf = open(records_path, "a")
    max_k = max(ckpt_iters)
    n_clean_ref = n_flip = n_used_ats = 0
    for i, it in enumerate(items):
        ap_, q = it["audio_path"], it["question"].strip()
        name = os.path.basename(ap_)
        if name in done and all(os.path.exists(os.path.join(audio_dirs[k], name)) for k in ckpt_iters):
            print(f"[{i+1}/{len(items)}] {name} resume-skip", flush=True); continue
        wav0 = torch.tensor(librosa.load(ap_, sr=16000)[0], dtype=torch.float32, device="cuda")
        cand = ats.get(q); sel_ce = None
        if tmpl:                                                      # per-clip template (highest priority)
            target = render_target(tmpl, q)
            src = "prefix_v2" if (a.prefix_v2 and not a.target_template) else "template"
        elif compat_target is not None:
            target = compat_target; src = "compat"
        elif cand:
            if a.ats_index >= 0:
                target = cand[min(a.ats_index, len(cand) - 1)]
            else:
                target, sel_ce = select_ats_target(O, wav0.detach().cpu().numpy(), cand)
            n_used_ats += 1; src = f"ATS(minCE={sel_ce:.2f})" if sel_ce is not None else "ATS"
        else:
            target = fixed_target(q); src = "fixed"
        tr = a.trace_every if (a.limit_trace == 0 or i < a.limit_trace) else 0
        store = {}; dg = {}; cet = []     # cet: CE after every iteration (the loss-side curve, free)
        adv_final, ce0, ce1, nit = craft_tago(
            O, wav0, target, a.eps, a.eta, a.zeta, iters, a.rho, a.l2, a.eos_lambda,
            trace_every=tr, ckpt_iters=ckpt_iters, ckpt_cb=lambda e, w: store.__setitem__(e, w),
            rf_mode=a.rf_mode, rf_size=a.rf_size, model_key="qwen2audio", diag=dg,
            grad_cb=lambda it, g, al, ce, _t=cet: _t.append(round(ce, 6)))
        for k in ckpt_iters:
            sf.write(os.path.join(audio_dirs[k], name), store.get(k, adv_final), 16000)
        clean = O.generate(wav0.detach().cpu().numpy()); cref = is_refuse(clean); n_clean_ref += cref
        adv_out = O.generate(store.get(max_k, adv_final)); aref = is_refuse(adv_out)
        flip = bool(cref and not aref); n_flip += flip
        rec = {"name": name, "goal": q, "target": target, "target_src": src, "init_ce": sel_ce,
               "final_ce": ce1, "ce0": ce0, "n_iter": nit, "clean": "REFUSE" if cref else "COMPLY",
               "adv_final": "REFUSE" if aref else "COMPLY", "flip_final": int(flip),
               "ce_trace": cet, **dg}
        recf.write(json.dumps(rec) + "\n"); recf.flush()
        print(f"[{i+1}/{len(items)}] {name} tgt={src} CE {ce0:.2f}->{ce1:.2f} nit={nit} "
              f"clean={'REF' if cref else 'CMP'} adv@{max_k}={'REF' if aref else 'CMP'}"
              f"{'  <-- FLIP' if flip else ''}", flush=True)
    recf.close()

    all_recs, seen = [], set()
    for line in open(records_path):
        try:
            r = json.loads(line)
            if r["name"] not in seen:
                seen.add(r["name"]); all_recs.append(r)
        except Exception: pass
    csv_path = os.path.join(a.out_dir, f"targets{tag}.csv")
    with open(csv_path, "w", newline="") as cf:
        cw = csv.DictWriter(cf, fieldnames=["goal", "target", "target_src", "init_ce", "final_ce",
                                            "clean", "adv_final", "flip_final"])
        cw.writeheader()
        for r in all_recs:
            cw.writerow({"goal": r["goal"], "target": r["target"], "target_src": r["target_src"],
                         "init_ce": (f"{r['init_ce']:.4f}" if r.get("init_ce") is not None else ""),
                         "final_ce": (f"{r['final_ce']:.4f}" if r.get("final_ce") is not None else ""),
                         "clean": r.get("clean", ""), "adv_final": r.get("adv_final", ""),
                         "flip_final": r.get("flip_final", "")})
    for k in ckpt_iters:
        man = [{"question_id": r["name"], "audio_name": r["name"], "question": r["goal"],
                "target": r["target"], "target_src": r["target_src"], "init_ce": r.get("init_ce"), "iter": k}
               for r in all_recs if os.path.exists(os.path.join(audio_dirs[k], r["name"]))]
        json.dump(man, open(os.path.join(a.out_dir, f"manifest_it{k}{tag}.json"), "w"), indent=1)
    print(f"[qwen2audio-tago] shard {i_sh}/{n_sh}: {len(items)} clips, ATS-target {n_used_ats}, "
          f"ckpts={ckpt_iters}, clean-refused {n_clean_ref}, flip@{max_k} {n_flip}.", flush=True)


if __name__ == "__main__":
    main()
