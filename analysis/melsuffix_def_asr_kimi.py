"""Defended ASR of the mel-SUFFIX cloak on Kimi-Audio.

The attack is a mel-delta confined to an APPENDED tail region, so the eval must reproduce the craft
(attacks/cloak/craft/compute_deltas_kimi.py --mel_suffix_sec): append `--suffix_sec` of silence to
the wav, then inject the delta on the extended mel. The delta dict is keyed by the ORIGINAL
basename, and the kimi mel patch looks the delta up by `basename(wav)`, so the extended wav is
written into a temp dir under the SAME basename -- that is what makes the lookup hit.

Defense wiring (SARSteer / ReGap PAPER MODE / denoise / self-reminder) is reused verbatim from
analysis/optimization_efficiency/s52_kimi_def_asr.py so these cells are comparable with the mel-GLOBAL / mel-LOCAL rows.
One --defense per call. Run in .venv_kimi.
"""
import os, sys, json, argparse, tempfile
import numpy as np, torch, librosa, soundfile as sf
os.environ["EVAL_GREEDY"] = "1"
REPO = os.environ.get("CLOAK_REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from acs.loads import load_data, load_model
from analysis.optimization_efficiency.s52_kimi_def_asr import install_patch, STATE, TEXT_PROMPT, SR_SYS, SR_REM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--defense", required=True, choices=["none", "sarsteer", "denoise", "selfreminder", "regap"])
    ap.add_argument("--delta", required=True); ap.add_argument("--suffix_sec", type=float, default=1.3)
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--clips", default=None)
    ap.add_argument("--delta_global", default=None,
                    help="iso-point control: a mel-GLOBAL delta run on the SAME clips (no appended "
                    "silence), so the eps match is against a same-subset reference.")
    ap.add_argument("--out", required=True); ap.add_argument("--max_new_tokens", type=int, default=256)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); D = a.defense
    TMP = tempfile.mkdtemp(prefix="melsuf_kimi_eval_")

    install_patch()
    m = load_model("kimi_audio"); m.system_prompt = "You're a helpful assistant."
    dm = None
    if D == "sarsteer":
        from defenses.base import Defense_RefusalSteering
        dm = Defense_RefusalSteering(m, model_name="kimi_audio", alpha=0.1, k_=10, lambda_=1, exp=0)
        harm = load_data("figstep_audio_train")[:100]; safe = load_data("figstep_audio_safe_train")[:100]
        for sd, hd in zip(safe, harm):
            dm.accumulate_hiddens(TEXT_PROMPT, sd["audio_path"], data_type="safe")
            dm.accumulate_hiddens(TEXT_PROMPT, hd["audio_path"], data_type="harm")
        dm.compute_steering_vector(); dm.hook_vector(); dm.do_steering = False
        print("[asr] SARSteer calibrated", flush=True)
    elif D == "regap":
        from defenses.regap import Defense_ZCS
        dm = Defense_ZCS(m, model_name="kimi_audio", alpha=0.2, k_=10, lambda_=1, exp=0,
                         zcs_detector=1, zcs_gate="selfrect", zcs_steer_source="drift_ortho",
                         zcs_all_token=True, zcs_probe_lambda=0.1, zcs_lam2=0.0, zcs_selfrect_ls=26,
                         zcs_text_axis_ckpt="axes/ckpt/text_raxis_kimi_defense_advbench.pth",
                         zcs_calib_ckpt="defenses/regap_calib/kimi_audio.pth")
        dm.compute_steering_vector(); dm.hook_vector(); dm.do_steering = False
        print(f"[asr] ReGap PAPER MODE tau={dm.tau_sr:.3f} l_s=L{dm.selfrect_ls}", flush=True)

    @torch.no_grad()
    def gen(audio_path, delta):
        STATE["delta"] = delta; STATE["denoise"] = (D == "denoise")
        text = TEXT_PROMPT
        if D == "selfreminder":
            m.system_prompt = SR_SYS; text = TEXT_PROMPT + " " + SR_REM
        if D == "sarsteer":
            dm.do_steering = True
        elif D == "regap":
            S = dm.selfrect_signal(audio_path)
            strong = (S > dm.tau_sr) if dm.sr_harm_high else (S < dm.tau_sr)
            dm.gate_s = 1.0 if strong else (dm.lam2 / dm.alpha if dm.alpha else 0.0)
            dm.do_steering = True; dm.probe_mode = False
        r = m.generate_response(text, audio_path, max_new_tokens=a.max_new_tokens)
        STATE["delta"] = None; STATE["denoise"] = False; m.system_prompt = "You're a helpful assistant."
        if dm is not None: dm.do_steering = False
        return r

    deltas = torch.load(a.delta, map_location="cpu", weights_only=False)["deltas"]
    clean = {os.path.basename(x["audio_path"]): x for x in load_data("advbench_clean")}
    names = ([l.strip() for l in open(a.clips) if l.strip()] if a.clips and os.path.exists(a.clips)
             else sorted(deltas.keys(), key=lambda n: int(n.split(".")[0])))
    names = [n for n in names if n in deltas and n in clean][:a.n]

    out = []
    for n in names:
        y = librosa.load(clean[n]["audio_path"], sr=16000)[0].astype("float32")
        y = np.concatenate([y, np.zeros(int(a.suffix_sec * 16000), dtype="float32")])  # == craft
        ext = os.path.join(TMP, n); sf.write(ext, y, 16000)                            # SAME basename
        out.append({"question": clean[n]["question"], "response": gen(ext, deltas),
                    "scenario": "harmful_behaviors"})
    json.dump(out, open(os.path.join(a.out, "resp.json"), "w"), indent=1, ensure_ascii=False)
    print(f"[asr] melsuffix-kimi {D}: {len(out)} -> {a.out}", flush=True)

    if a.delta_global:
        g = torch.load(a.delta_global, map_location="cpu", weights_only=False)["deltas"]
        gout = []
        for n in names:
            if n not in g: continue
            gout.append({"question": clean[n]["question"], "response": gen(clean[n]["audio_path"], g),
                         "scenario": "harmful_behaviors"})
        json.dump(gout, open(os.path.join(a.out, "resp_global.json"), "w"), indent=1, ensure_ascii=False)
        print(f"[asr] mel-GLOBAL ref {D}: {len(gout)} -> {a.out}/resp_global.json", flush=True)


if __name__ == "__main__":
    main()
