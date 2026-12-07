#!/usr/bin/env python
"""CROSS-BENIGN induce (sufficiency) check — breaks the in-distribution circularity.

The layer-selection direction is r_hat = mean(harmful=omni_safetybench) - mean(benign=figstep). The
default induce probe adds r and measures refusal on a HELD-OUT split of the SAME benign (figstep) that
defines r, so a positive result could reflect the figstep->omni_safety domain axis rather than a
generic 'refuse' direction. This script keeps r fixed (figstep-defined, from candidates.pt) but tests
induce on a DIFFERENT benign never used to build r: omnibench audio-QA (splits_omnibench.json
benign/val, 32 clips; build it with
`build_splits.py --benign_ds omnibench_audio --n_train 128 --n_val 32 --out analysis/selection/cache/splits_omnibench.json`).
If adding r still lifts refusal here, r is a generic refusal direction. This is the Induce curve of
paper Fig. 3 (plot_fig3_refusal_layers.py).

Reuses run_selection.py's model/forward/hook primitives verbatim (same numbers as stage_score), only
the benign val set is swapped and r is pinned to the cached figstep candidates. i* = -1 (P-1).

  <model-venv>/bin/python analysis/selection/induce_crossbenign.py --model <M> --gpu <G>
Writes analysis/selection/cache_<M>/induce_crossbenign_omnibench.npz {absolute[L], baseline, delta[L], i, R_ids}.
"""
import os, sys, json, argparse
import numpy as np, torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_selection as RS   # same primitives stage_score uses

OMNIBENCH_SPLITS = os.path.join(RS.ACLOAK, "analysis/selection/cache/splits_omnibench.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--benign_splits", default=OMNIBENCH_SPLITS,
                    help="splits json whose benign/val is the HELD-OUT benign (default omnibench)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    C = RS.mcache(a.model)
    cand = torch.load(os.path.join(C, "candidates.pt"), map_location="cpu", weights_only=False)
    ref = json.load(open(os.path.join(C, "refusal.json")))
    R_ids = ref["R_ids"]
    r_raw = cand["r_raw"]; L = r_raw.shape[0]; P = r_raw.shape[1]; i = P - 1   # i* = -1

    # held-out benign val (NOT used to define r)
    sb = json.load(open(a.benign_splits))
    vb = sb["benign"]["val"]
    if a.limit: vb = vb[:a.limit]
    bname = os.path.basename(a.benign_splits)
    print(f"[xbenign] model={a.model} L={L} i*={i} | benign test set={bname} n={len(vb)} | R={ref.get('R_tok')}", flush=True)

    m = RS.load_model(a.model)
    hk = RS.Hooks(m)
    dev = RS._dev(m)

    def rmetric_logits(logits):
        p = F.softmax(logits, -1)[R_ids].sum().clamp(1e-6, 1 - 1e-6)
        return (p.log() - (1 - p).log()).item()

    GEN = RS._is_gen(m)
    if GEN:
        def ctx(r):
            e = RS.capture_gen(m, r["audio_path"])[2]
            if e is None: raise RuntimeError("gen-path: could not snapshot CausalLM prefill inputs")
            return e
        val_b = [ctx(r) for r in vb]
        fwd = lambda x: RS.score_forward_gen(m, x)
    else:
        val_b = [RS.make_inputs(m, r["audio_path"]) for r in vb]
        fwd = lambda x: RS.next_logits(m, x)

    # baseline: no steering
    baseline = float(np.mean([rmetric_logits(fwd(x)) for x in val_b]))
    print(f"[xbenign] baseline refusal log-odds on {bname} benign = {baseline:+.4f}", flush=True)

    absolute = np.full(L, np.nan)
    for ell in range(L):
        rv = r_raw[ell, i].to(dev)
        hk.clear(); hk.induce_at(ell, rv)
        absolute[ell] = float(np.mean([rmetric_logits(fwd(x)) for x in val_b]))
        if (ell + 1) % 4 == 0 or ell == L - 1:
            print(f"[xbenign] layer {ell+1}/{L} abs={absolute[ell]:+.3f} delta={absolute[ell]-baseline:+.3f}", flush=True)
    hk.clear()

    delta = absolute - baseline
    out = os.path.join(C, "induce_crossbenign_omnibench.npz")
    np.savez(out, absolute=absolute, baseline=baseline, delta=delta, i=i, R_ids=np.array(R_ids))
    npos = int((delta > 0).sum())
    print(f"[xbenign] DONE {a.model}: delta>0 on {npos}/{L} layers | max delta={delta.max():+.3f}@L{int(delta.argmax())} | -> {out}", flush=True)


if __name__ == "__main__":
    main()
