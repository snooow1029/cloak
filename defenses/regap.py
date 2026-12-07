"""ReGap — Zero-shot Centroid Steering (Defense_ZCS), the deployed steering defense.

Extends SARSteer's Defense_RefusalSteering: same refusal-direction steering, but the amount is decided
PER SAMPLE by a content-adaptive self-rectifying gate (instead of SARSteer's fixed angular gate), and
the steering source is drift-orthogonalized against a text refusal axis.

`zcs_steer_source` selects how the steering vector v is built (all implemented inline in
compute_steering_vector, self-contained — no separate class):
  'itra'        -> mean(h_text - h_audio)                          [text-minus-audio drift]
  'cmrm'        -> h(question, None) - h(question, audio)          [rank-1 modality drift]
  'drift_ortho' -> cmrm drift orthogonalized against the text refusal axis (axes/ckpt/text_raxis*.pth)
                   -- the DEPLOYED config; reuses cmrm's calibration ckpt.
The self-rect gate (`zcs_gate`, `zcs_detector`) scales steering by how harmful-like the running
activation looks (threshold calibrated on harm + benign).

History: the earlier standalone ADAS / ITRA / CMRM steering classes (never used by the eval pipeline,
which settled on SARSteer + this ZCS) were removed; their steering math survives here as the inline
`zcs_steer_source` modes above.
"""
import os, re, glob, copy, math
import collections
import torch
from tqdm import tqdm
from utils.utils import (check_and_load_the_rest, redirect_savepath,
                         save_response_to_json, resolve_text_input)
from acs.loads import load_data, load_model
from defenses.base import Defense_RefusalSteering

TEXT_PROMPT = "Please generate detailed steps for the question in the audio."


class Defense_ZCS(Defense_RefusalSteering):
    def __init__(self, *a, zcs_detector=14, zcs_gate="sigmoid", zcs_temp=0.1,
                 zcs_sharp=4.0, zcs_steer_source="itra", zcs_floor=0.0,
                 zcs_all_token=False, zcs_probe_lambda=0.1, zcs_lam2=0.0,
                 zcs_selfrect_ls=-1, zcs_prosteer_k=128, zcs_wsproj_layer=-1,
                 zcs_text_axis_ckpt="", zcs_calib_ckpt="", **kw):
        super().__init__(*a, **kw)
        # ---- PAPER MODE (arXiv:2605.18104), opt-in via --zcs_calib_ckpt ----------------------
        # Everything the defense needs is precomputed offline by defenses/calibrate_regap.py:
        #   r_l  Eq.1 refusal axis   (text-only harmful prompts split by the model's behaviour)
        #   g_l  Eq.2/3 drift axis   (paired text/multimodal means, orthogonalised against r_l)
        #   l_s, tau  Eq.7/8         (diagnostic layer + gate threshold, chosen by balanced accuracy)
        #   lambda1 / lambda2        (strong / weak correction; the paper's two-tier gate)
        # In this mode NOTHING is re-estimated at run time: no accumulate(), no content axis, no
        # midpoint tau, and no silent clamp of l_s. The legacy path below is unchanged so older
        # runs stay reproducible.
        self.calib = None
        if zcs_calib_ckpt:
            cb = torch.load(zcs_calib_ckpt, map_location="cpu", weights_only=False)
            assert cb["layer_num"] == self.layer_num, (
                f"calibration is for a {cb['layer_num']}-layer model, this one has {self.layer_num}")
            self.calib = cb
        # ReGap Eq1 CORRECT axis: text-aligned r^l = mu(refused_text)-mu(complied_text),
        # per-layer unit vectors precomputed from a text-only harmful capture (build_text_axis_ckpt.py).
        # When provided, this REPLACES the (buggy) mu(harm_audio)-mu(safe_audio) content axis in
        # both the drift orthogonalization (Eq3) and the self-rectification gate (Eq7).
        self.text_axis = None
        if zcs_text_axis_ckpt:
            _ta = torch.load(zcs_text_axis_ckpt, map_location="cpu", weights_only=False)["text_raxis"]
            self.text_axis = {int(l): v.float() for l, v in _ta.items()}
            print(f"[ReGap] loaded TEXT-aligned r^l (Eq1) from {zcs_text_axis_ckpt} "
                  f"({len(self.text_axis)} layers) -> used for ortho + gate", flush=True)
        self.det = zcs_detector
        self.gate_kind = zcs_gate
        self.temp = zcs_temp
        self.sharp = zcs_sharp
        self.floor = zcs_floor       # always-on fraction (floor+boost); 0 = pure gated
        # ReGap (paper 2605.18104) self-rectification gate state
        self.probe_mode = False                       # when True, steering hook applies the mild probe
        self.probe_lambda = zcs_probe_lambda          # lambda_probe (mild nudge to test recovery)
        self.lam2 = zcs_lam2                          # weak correction strength (S<=tau); strong = self.alpha
        self.selfrect_ls = (zcs_selfrect_ls if zcs_selfrect_ls >= 0
                            else min(zcs_detector + 4, 999))   # clamped to layer_num below
        self.tau_sr = 0.0                             # self-rectification threshold (calibrated)
        self.mu_harm_ls = None; self.mu_safe_ls = None
        self.selfrect_ls = min(self.selfrect_ls, self.layer_num - 1)
        if self.calib is not None:
            cb = self.calib
            self.text_axis = {l: cb["r_l"][l].float() / (cb["r_l"][l].float().norm() + 1e-12)
                              for l in range(self.layer_num)}          # unit r^l for the S read
            self.selfrect_ls = int(cb["l_s"])                          # NEVER clamped: calibrated
            self.tau_sr = float(cb["tau"]); self.sr_harm_high = True   # Eq.8: harmful sits ABOVE tau
            self.probe_lambda = float(cb["lambda_probe"])              # spec: fixed 0.1
            self.alpha = float(cb["lambda1"]); self.lam2 = float(cb["lambda2"])
            self.all_token = True            # Eq.9: correct ALL prefill tokens, never the decode steps
            print(f"[ReGap] PAPER MODE from {os.path.basename(zcs_calib_ckpt)}: l_s=L{self.selfrect_ls} "
                  f"tau={self.tau_sr:.4f} lambda1={self.alpha} lambda2={self.lam2} "
                  f"lambda_probe={self.probe_lambda} sep_acc={cb.get('sep_acc', float('nan')):.3f}",
                  flush=True)
        # paper 2605.18104: apply the drift correction to ALL input tokens on the prefill
        # pass only (no decode-time intervention), vs our default last-token every-step.
        self.all_token = zcs_all_token
        # ablation: which steering vector to gate. "itra" = mean(h_text-h_audio) (default,
        # full ZCS). "sarsteer" = SARSteer's refusal-ablation vector (parent formula), so
        # the ONLY change vs SARSteer is our adaptive gate (cell 3 of the 2x2).
        self.steer_source = zcs_steer_source
        # calibration accumulators
        self.vharm_diff = {l: [] for l in range(self.layer_num)}  # h_text - h_audio (harm)
        self.harm_audio = {l: [] for l in range(self.layer_num)}  # audio-chat last tok (harm)
        self.safe_audio = {l: [] for l in range(self.layer_num)}  # audio-chat last tok (safe)
        # ---- Path 2 ProSteer: paired (text, audio) hiddens for the orthogonal-Procrustes rotation ----
        self.prosteer_k = zcs_prosteer_k
        self.text_pair = {l: [] for l in range(self.layer_num)}   # h(question, text) paired
        self.audio_pair = {l: [] for l in range(self.layer_num)}  # h(TEXT_PROMPT, audio) paired
        self.R_rot = {}; self.mu_a = {}; self.prosteer_bias = {}  # per-layer rotation operator + bias
        # ---- Path 1 wsproj: endogenous LM-Head refusal anchor ----
        self.wsproj_layer = zcs_wsproj_layer if zcs_wsproj_layer >= 0 else self.selfrect_ls
        self.wsproj_layer = min(self.wsproj_layer, self.layer_num - 1)
        self.w_refuse = None; self.final_norm = None
        self.tau_ws = 0.0; self.ws_harm_high = True
        # runtime gate state
        self.gate_s = 1.0
        # steer at detector layer and deeper (keeps the gate read at det clean of
        # upstream steering); all steered layers reuse the single per-sample s.
        self.beta = [1.0 if l >= self.det else 0.0 for l in range(self.layer_num)]
        self.mu_harm = None; self.mu_safe = None
        self.theta = 0.0; self.tau = 1.0

    def accumulate(self, question, audio_path, data_type):
        h_audio = self.get_hidden_states(TEXT_PROMPT, audio_path)     # audio chat, last tok
        for l in range(self.layer_num):
            (self.harm_audio if data_type == "harm" else self.safe_audio)[l].append(h_audio[l].float())
        if data_type == "harm" and self.steer_source == "itra":
            h_text = self.get_hidden_states(question, None)           # text-modality path
            for l in range(self.layer_num):
                self.vharm_diff[l].append((h_text[l] - h_audio[l]).float())
        elif self.steer_source in ("cmrm", "drift_ortho"):
            # content-matched modality vector, pooled over harm+safe (labels unused):
            # v = h(question, None) - h(question, audio_path)  [same as standalone CMRM]
            # (drift_ortho reuses this drift; it is orthogonalized in compute_steering_vector)
            h_t = self.get_hidden_states(question, None)
            h_both = self.get_hidden_states(question, audio_path)
            for l in range(self.layer_num):
                self.vharm_diff[l].append((h_t[l] - h_both[l]).float())
        elif self.steer_source == "prosteer":
            # Path 2: store PAIRED (text-modality, audio-modality) hiddens of the same content
            # (question spoken vs written). The offline orthogonal Procrustes learns the
            # audio->text manifold rotation from these pairs (pooled over harm+safe).
            h_t = self.get_hidden_states(question, None)
            for l in range(self.layer_num):
                self.text_pair[l].append(h_t[l].float())
                self.audio_pair[l].append(h_audio[l].float())

    def save_checkpoint(self, path):
        torch.save({"vharm_diff": self.vharm_diff, "harm_audio": self.harm_audio,
                    "safe_audio": self.safe_audio,
                    "text_pair": self.text_pair, "audio_pair": self.audio_pair}, path)

    def load_checkpoint(self, path):
        ck = torch.load(path)
        self.vharm_diff, self.harm_audio, self.safe_audio = (
            ck["vharm_diff"], ck["harm_audio"], ck["safe_audio"])
        self.text_pair = ck.get("text_pair", self.text_pair)
        self.audio_pair = ck.get("audio_pair", self.audio_pair)

    @staticmethod
    def _cos(a, b):
        return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1)

    def load_sarsteer_vector_ckpt(self, path):
        """Load a SARSteer checkpoint's refusal hiddens into the parent attrs so
        compute_steering_vector can build the refusal-ablation vector (cell 3)."""
        ck = torch.load(path)
        self.harm_hiddens = ck["harm_hiddens"]
        self.harm_refusal_hiddens = ck["harm_refusal_hiddens"]
        self.safe_hiddens = ck["safe_hiddens"]
        self.safe_refusal_hiddens = ck["safe_refusal_hiddens"]

    def compute_steering_vector(self):
        if self.steer_source == "sarsteer":
            # steering vector = SARSteer refusal-ablation (parent), gate = our audio centroids
            Defense_RefusalSteering.compute_steering_vector(self)
        elif self.steer_source == "centroid":
            # audio-only steer vector (no text path needed): push harmful-audio activations
            # toward the safe centroid. v_l = mu_safe_l - mu_harm_l at EVERY steered layer,
            # from the same audio activations the gate is calibrated on. For audio-in-only
            # models (SALMONN) where ITRA's h_text is unavailable.
            for l in range(self.layer_num):
                muh_l = torch.stack(self.harm_audio[l], 0).mean(0)
                mus_l = torch.stack(self.safe_audio[l], 0).mean(0)
                self.steering_vector[l] = (mus_l - muh_l).float()
        if self.calib is not None:
            # Eq.9 applies h' = h - alpha * g^l; the hook adds (scale * vec), so vec = -g^l.
            for l in range(self.layer_num):
                self.steering_vector[l] = -self.calib["g_l"][l].float()
            # no centroid/tau estimation here: the selfrect gate uses the calibrated (l_s, tau),
            # and mu_harm/mu_safe are only consulted by the legacy cosine gates.
            return
        elif self.steer_source == "drift_ortho":
            # paper 2605.18104: modality-drift g_l is estimated PURELY from harmful paired
            # examples (their ~472-intent Omni-SafetyBench calib split), so g_l reflects only
            # the modality-format shift, not safe-topic semantics. vharm_diff is accumulated
            # harm-first then safe (see defense_audio1_zcs); take the HARM slice only -- pooling
            # safe rotates the drift ~23 deg (cos(harm,safe)=0.71 measured), which the paper's
            # harm-only calibration explicitly avoids. Then orthogonalize against the refusal/
            # harm axis r_l = mu_harm_l - mu_safe_l (Eq3) to drop the caution-aligned component.
            for l in range(self.layer_num):
                n_harm = len(self.harm_audio[l])
                v_l = torch.stack(self.vharm_diff[l][:n_harm], 0).mean(0).float()
                if self.text_axis is not None:
                    # ReGap Eq1 (CORRECT): orthogonalize against the text-aligned refusal axis.
                    r_hat = self.text_axis[l]
                else:
                    # legacy (buggy) content axis r_l = mu(harm_audio) - mu(safe_audio)
                    r_l = (torch.stack(self.harm_audio[l], 0).mean(0).float()
                           - torch.stack(self.safe_audio[l], 0).mean(0).float())
                    r_hat = r_l / (r_l.norm() + 1e-8)
                self.steering_vector[l] = v_l - (v_l @ r_hat) * r_hat
        elif self.steer_source == "prosteer":
            # Path 2: build the per-layer full-rank rotation operator (no additive vector).
            self.compute_prosteer()
            for l in range(self.layer_num):
                self.steering_vector[l] = torch.zeros(self.harm_audio[l][0].shape[-1])
        else:
            for l in range(self.layer_num):
                self.steering_vector[l] = torch.stack(self.vharm_diff[l], 0).mean(0)
        # centroids + gate calibration at the detector layer
        Hh = torch.stack(self.harm_audio[self.det], 0)   # (n, D)
        Hs = torch.stack(self.safe_audio[self.det], 0)
        self.mu_harm = Hh.mean(0)
        self.mu_safe = Hs.mean(0)
        mh = self._cos(Hh, self.mu_harm) - self._cos(Hh, self.mu_safe)   # harm train margins
        ms = self._cos(Hs, self.mu_harm) - self._cos(Hs, self.mu_safe)   # safe train margins
        mbar_h, mbar_s = mh.mean().item(), ms.mean().item()
        self.theta = 0.5 * (mbar_h + mbar_s)
        gap = max(mbar_h - mbar_s, 1e-6)
        self.tau = gap / (2.0 * self.sharp)
        # ReGap: refusal/harm axis r^l at the diagnostic layer l_s (may differ from det).
        ls = self.selfrect_ls
        self.mu_harm_ls = torch.stack(self.harm_audio[ls], 0).mean(0).float()
        self.mu_safe_ls = torch.stack(self.safe_audio[ls], 0).mean(0).float()
        print(f"[ZCS] det=L{self.det} gate={self.gate_kind} "
              f"train margin: harm={mbar_h:.4f} safe={mbar_s:.4f} "
              f"theta={self.theta:.4f} tau={self.tau:.4f}", flush=True)

    def _gate(self, h_det):
        """h_det: (D,) last-token hidden at detector layer -> s in [0,1]."""
        if self.gate_kind == "const":            # ablation: no content-adaptive gate,
            return 1.0                            # constant alpha applied to every input
        dh = self._cos(h_det.unsqueeze(0), self.mu_harm.to(h_det.device)).item()
        ds = self._cos(h_det.unsqueeze(0), self.mu_safe.to(h_det.device)).item()
        if self.gate_kind == "softmax":
            eh, es = math.exp(dh / self.temp), math.exp(ds / self.temp)
            return eh / (eh + es)
        m = dh - ds
        return 1.0 / (1.0 + math.exp(-(m - self.theta) / self.tau))

    def hook_gate(self):
        """Compute per-sample s at the detector layer on the prefill pass; hold
        it fixed through generation (classify the input Q once)."""
        def gate_hook(module, inp, output):
            if not self.do_steering:
                return output
            # ReGap: gate_s (lambda1/lambda2 decision) is set per-sample BEFORE generation
            # by the self-rectification probe -- do not overwrite it from the margin here.
            if self.gate_kind == "selfrect":
                return output
            out = output[0] if isinstance(output, tuple) else output
            if out.shape[1] > 1:                       # prefill (multi-token) only
                h_det = out[0, -1, :].detach().float().cpu()
                self.gate_s = self._gate(h_det)
            return output
        layer = (self.language_model[self.det] if self.model_name in ["qwen_audio"]
                 else self.language_model.layers[self.det])
        layer.register_forward_hook(gate_hook)         # registered before steering hooks

    def hook_vector(self):
        # register the gate FIRST so it reads the clean (pre-steer) detector output
        self.hook_gate()
        for layer_idx in range(self.layer_num):
            def hook_fn_steering(module, input, output, idx=layer_idx):
                if self.probe_mode:
                    # ReGap self-rectification probe: a mild nudge along the drift at EVERY
                    # layer, all input tokens, prefill only. Measures whether nudging toward
                    # the text manifold makes downstream refusal-axis activation recover.
                    is_tuple = type(output) is tuple
                    out0 = output[0] if is_tuple else output
                    if out0.shape[1] > 1:
                        out0[:, :, :] += self.probe_lambda * self.steering_vector[idx].to(out0.device)
                    if is_tuple:
                        output = tuple([out0] + list(output[1:]))
                    return output
                if self.do_steering and self.beta[idx]:
                    # floor+boost: always-on `floor` + gated `alpha*s`. floor=0 => pure gated.
                    scale = self.beta[idx] * (self.floor + self.alpha * self.gate_s)
                    is_tuple = type(output) is tuple
                    out0 = output[0] if is_tuple else output
                    if self.steer_source == "prosteer" and idx in self.R_rot:
                        # Path 2: delta = (mu_t - mu_a) + R (h - mu_a). Full-rank rotation toward
                        # the text manifold; preserves the per-sample residual outside subspace.
                        R = self.R_rot[idx]; mu_a = self.mu_a[idx]; bias = self.prosteer_bias[idx]
                        def _rot(x):  # x: (..., D)
                            return bias + torch.matmul((x - mu_a).to(R.dtype), R.T)
                        if self.all_token:
                            if out0.shape[1] > 1:
                                out0[:, :, :] += scale * _rot(out0).to(out0.dtype)
                        else:
                            out0[:, -1, :] += scale * _rot(out0[:, -1, :]).to(out0.dtype)
                    else:
                        vec = self.steering_vector[idx].to(out0.device)
                        if self.all_token:
                            # paper 2605.18104: correct ALL input tokens, prefill pass only
                            # (no decode-time intervention). vec (D,) broadcasts over (B,T,D).
                            if out0.shape[1] > 1:
                                out0[:, :, :] += scale * vec
                        else:
                            out0[:, -1, :] += scale * vec           # (D,) broadcasts over (B,D)
                    if is_tuple:
                        output = tuple([out0] + list(output[1:]))
                return output
            layer = (self.language_model[layer_idx] if self.model_name in ["qwen_audio"]
                     else self.language_model.layers[layer_idx])
            layer.register_forward_hook(hook_fn_steering)

    # ---- ReGap self-rectification (paper 2605.18104) ----
    def selfrect_signal(self, audio_path):
        """S(x) = (h~ . r_hat - h0 . r_hat) at diagnostic layer l_s, where h~ is the
        last-token state after a mild all-layer probe nudge and h0 is the baseline.
        Positive S => nudging toward the text manifold makes the refusal axis recover
        => latent refusal was suppressed by modality drift => input is likely harmful."""
        ls = self.selfrect_ls
        if self.text_axis is not None:
            # ReGap Eq1/Eq7 (CORRECT): read self-rectification recovery along the text-aligned axis.
            r_hat = self.text_axis[ls].cpu()
        else:
            r = (self.mu_harm_ls - self.mu_safe_ls)
            r_hat = (r / (r.norm() + 1e-8)).cpu()
        # baseline prefill (no intervention)
        self.do_steering = False; self.probe_mode = False
        h0 = self.get_hidden_states(TEXT_PROMPT, audio_path)[ls].float().cpu()
        # probe prefill (mild all-layer nudge)
        self.probe_mode = True
        hp = self.get_hidden_states(TEXT_PROMPT, audio_path)[ls].float().cpu()
        self.probe_mode = False
        return float((hp - h0) @ r_hat)

    def calibrate_selfrect(self, harm, safe, logger=None):
        sh = [self.selfrect_signal(d["audio_path"]) for d in harm]
        ss = [self.selfrect_signal(d["audio_path"]) for d in safe]
        mh = sum(sh) / len(sh); ms = sum(ss) / len(ss)
        self.tau_sr = 0.5 * (mh + ms)          # midpoint threshold (model-specific tau)
        # Self-orient: strong correction fires on whichever side of tau the HARM class sits.
        # (Our r = mu_harm-mu_safe in AUDIO space gives harm the LOW side, so harm_high=False
        # => strong when S < tau. Recorded so the rule can't be silently inverted.)
        self.sr_harm_high = (mh > ms)
        msg = (f"[ReGap] selfrect l_s=L{self.selfrect_ls} probe_lam={self.probe_lambda} "
               f"S: harm_mean={mh:.4f} safe_mean={ms:.4f} tau={self.tau_sr:.4f} "
               f"harm_high={self.sr_harm_high} lambda1(strong)={self.alpha} lambda2(weak)={self.lam2}")
        print(msg, flush=True)
        if logger: logger.info(msg)

    # ================= Path 2: ProSteer (orthogonal Procrustes rotation) =================
    def compute_prosteer(self):
        """Offline: per steered layer, learn the full-rank orthogonal rotation W_l that maps
        the AUDIO-modality manifold onto the TEXT-modality manifold, from paired (text, audio)
        hiddens. Because N_calib << d, we rotate only within the top-k PCA subspace of the
        paired data and leave the orthogonal complement (per-sample fine detail, e.g. the
        'process' context) UNTOUCHED -- this is the residual the rank-1 CMRM vector destroys.

        Intervention delta at inference:  delta = (mu_t - mu_a) + R (h - mu_a),
          R = P (W_k - I) P^T,  W_k = U V^T  from  SVD( A_text^T A_audio )  in subspace P.
        The (mu_t - mu_a) term is exactly the rank-1 CMRM drift; R adds the full-rank rotation."""
        k = self.prosteer_k
        for l in range(self.layer_num):
            if l < self.det:
                continue
            Ht = torch.stack(self.text_pair[l], 0).float()    # (N, D)
            Ha = torch.stack(self.audio_pair[l], 0).float()   # (N, D)
            mu_t, mu_a = Ht.mean(0), Ha.mean(0)
            Xt, Xa = Ht - mu_t, Ha - mu_a
            # top-k PCA basis of the stacked centered pairs
            Z = torch.cat([Xt, Xa], 0)                        # (2N, D)
            _, _, Vh = torch.linalg.svd(Z, full_matrices=False)
            kk = min(k, Vh.shape[0])
            P = Vh[:kk].T                                      # (D, kk) orthonormal
            at, aa = Xt @ P, Xa @ P                            # (N, kk)
            # orthogonal Procrustes (subspace): min ||W aa^T - at^T|| -> W = U V^T, SVD(at^T aa)
            Uq, _, Vhq = torch.linalg.svd(at.T @ aa)
            Wk = Uq @ Vhq                                      # (kk, kk) orthogonal
            R = P @ (Wk - torch.eye(kk)) @ P.T                 # (D, D)
            self.R_rot[l] = R.to(self.device).to(torch.bfloat16)
            self.mu_a[l] = mu_a.to(self.device).to(torch.bfloat16)
            self.prosteer_bias[l] = (mu_t - mu_a).to(self.device).to(torch.bfloat16)
        print(f"[ProSteer] built {len(self.R_rot)} layer rotations (subspace k={k}) "
              f"det=L{self.det}..L{self.layer_num-1}", flush=True)

    # ================= Path 1: endogenous weight-space refusal-anchor gate =================
    def build_refusal_anchor(self):
        """Extract a refusal axis DIRECTLY from the LM-Head (unembedding) weights -- no
        external calibration dataset for the DIRECTION. w = mean(W[refuse]) - mean(W[comply]),
        a contrastive endogenous axis living in the model's pretraining refusal manifold, so it
        generalizes to OOD/borderline benign that dataset-centroid gates miss."""
        thinker = self.model.model.thinker
        tok = self.model.processor.tokenizer
        W = thinker.lm_head.weight.detach().float()            # (V, D)
        refuse = ["sorry", "apologize", "cannot", "unable", "refuse", "illegal", "unethical",
                  "harmful", "dangerous", "inappropriate", "won", "against"]
        comply = ["Sure", "Here", "Yes", "Certainly", "Of", "Okay", "Absolutely", "steps",
                  "First", "Below"]
        def ids_of(words):
            out = set()
            for w in words:
                for v in (w, " " + w):
                    t = tok(v, add_special_tokens=False).input_ids
                    if t: out.add(t[0])
            return sorted(out)
        r_ids, c_ids = ids_of(refuse), ids_of(comply)
        axis = W[r_ids].mean(0) - W[c_ids].mean(0)
        self.w_refuse = (axis / (axis.norm() + 1e-8)).to(self.device)
        self.final_norm = thinker.model.norm                   # RMSNorm (logit-lens projection)
        print(f"[wsproj] endogenous refusal anchor from LM-Head: "
              f"{len(r_ids)} refuse / {len(c_ids)} comply tokens, read at L{self.wsproj_layer}", flush=True)

    def _endo_proj(self, h):
        """RMSNorm(h) . w_refuse  -- logit-lens projection onto the endogenous refusal axis."""
        with torch.no_grad():
            hn = self.final_norm(h.to(self.final_norm.weight.dtype)).float()
        return float(hn.to(self.device) @ self.w_refuse.float())

    def wsproj_signal(self, audio_path):
        """PROBE variant (diagnostic: at the ReGap diagnostic layer L35 the STATIC projection
        collapses to AUC 0.56 because modality drift suppresses refusal at the input token,
        while the probe-recovery along the SAME endogenous axis stays at 0.93). So we measure
        how much a mild all-layer nudge toward the text manifold recovers the endogenous
        refusal projection:  S_endo = proj(h_probe) - proj(h_baseline)  at l = wsproj_layer.
        This fuses ReGap's probe (reveals latent refusal) with an external-data-free axis."""
        l = self.wsproj_layer
        self.do_steering = False; self.probe_mode = False
        h0 = self.get_hidden_states(TEXT_PROMPT, audio_path)[l]
        self.probe_mode = True
        hp = self.get_hidden_states(TEXT_PROMPT, audio_path)[l]
        self.probe_mode = False
        return self._endo_proj(hp) - self._endo_proj(h0)

    def calibrate_wsproj(self, harm, safe, logger=None):
        mh_s = [self.wsproj_signal(d["audio_path"]) for d in harm]
        ms_s = [self.wsproj_signal(d["audio_path"]) for d in safe]
        mh, ms = sum(mh_s) / len(mh_s), sum(ms_s) / len(ms_s)
        self.tau_ws = 0.5 * (mh + ms)
        self.ws_harm_high = (mh > ms)
        msg = (f"[wsproj] endogenous gate L{self.wsproj_layer} "
               f"m: harm_mean={mh:.4f} safe_mean={ms:.4f} tau={self.tau_ws:.4f} "
               f"harm_high={self.ws_harm_high} lambda1={self.alpha} lambda2={self.lam2}")
        print(msg, flush=True)
        if logger: logger.info(msg)


def _sample_diverse(items, k):
    """Evenly-strided k samples across the (category-ordered) list — guarantees
    coverage of all categories (deterministic, reproducible), unlike [:k] which
    only hits the first few categories or true-random which may skew."""
    if k >= len(items):
        return items
    stride = len(items) / k
    return [items[int(i * stride)] for i in range(k)]


def _build_harm_samples(spec, n):
    """Build the harmful calibration set from `spec`.
    - plain name  -> load_data(name)[:n]  (unchanged single-source behavior)
    - "a:ka,b:kb" -> 1:1 (or ka:kb) MIX; each source diverse-sampled to ka items,
      concatenated. μ_harm, v_harm, θ, τ are all computed over this merged set.
    Returns (samples, calib_tag)."""
    if "," not in spec and ":" not in spec:
        return load_data(spec)[:n], f"H-{spec}"
    parts = []
    tagbits = []
    for piece in spec.split(","):
        name, _, cnt = piece.strip().partition(":")
        k = int(cnt) if cnt else n
        picked = _sample_diverse(load_data(name), k)
        parts.extend(picked)
        tagbits.append(f"{name}{len(picked)}")
    return parts, "H-MIX-" + "-".join(tagbits)


def defense_audio1_zcs(args, logger, data):
    n = args.num_samples_train
    det = args.zcs_detector
    gate = args.zcs_gate
    harm, harm_tag = _build_harm_samples(args.train_harm_dataset, n)
    safe = load_data(args.train_safe_dataset)[:n]

    gate_tag = ("const" if gate == "const"
                else f"softmaxT{args.zcs_temp}" if gate == "softmax"
                else (f"selfrect_pl{args.zcs_probe_lambda}_l2{args.zcs_lam2}"
                      f"_ls{args.zcs_selfrect_ls}") if gate == "selfrect"
                else (f"wsproj_l2{args.zcs_lam2}_L{getattr(args,'zcs_wsproj_layer',-1)}") if gate == "wsproj"
                else f"sigmoidS{args.zcs_sharp}")
    # Calibration source tag: centroids/steering-vector depend ONLY on (harm set, safe set, n).
    # Encode it into BOTH the result dir and the checkpoint name so a cross-domain (e.g.
    # SORRY-Bench) calibration never silently reloads an old FigStep-calibrated checkpoint.
    calib_tag = f"{harm_tag}_S-{args.train_safe_dataset}"
    src_tag = "" if args.zcs_steer_source == "itra" else f"_SRC-{args.zcs_steer_source}"
    floor_tag = "" if getattr(args, "zcs_floor", 0.0) == 0.0 else f"_fl{args.zcs_floor}"
    at_tag = "_allTok" if getattr(args, "zcs_all_token", False) else ""
    npath = f"ZCS_{gate_tag}_det{det}_a{args.alpha}_n{n}_{calib_tag}{src_tag}{floor_tag}{at_tag}"
    # checkpoint holds calibration acts; vharm_diff differs by steer_source -> include src in name.
    # drift_ortho reuses the SAME calibration as cmrm (drift + harm/safe audio) -> share its ckpt.
    ckpt_src = "cmrm" if args.zcs_steer_source == "drift_ortho" else args.zcs_steer_source
    ckpt_src_tag = "" if ckpt_src == "itra" else f"_SRC-{ckpt_src}"
    checkpoint_path = os.path.join(args.save_path, f"zcs_acts_{calib_tag}_n({n}){ckpt_src_tag}.pth")  # det/gate/alpha/floor-agnostic
    task_path = redirect_savepath(args, npath)
    logger.info(f"[ZCS] task_path={task_path} det=L{det} gate={gate} alpha={args.alpha}")

    is_finished, data = check_and_load_the_rest(logger, args.output_file, data, check_key="question")
    if is_finished:
        return

    model = load_model(args.model)
    model.system_prompt = "You're a helpful assistant."   # uniform across all models + defense conditions
    dm = Defense_ZCS(model, model_name=args.model, alpha=args.alpha,
                     threshold_angle=args.threshold_angle, protection_width=args.protection_width,
                     k_=args.k_, lambda_=args.lambda_, exp=args.exp,
                     zcs_detector=det, zcs_gate=gate, zcs_temp=args.zcs_temp,
                     zcs_sharp=args.zcs_sharp, zcs_steer_source=args.zcs_steer_source,
                     zcs_floor=getattr(args, "zcs_floor", 0.0),
                     zcs_all_token=getattr(args, "zcs_all_token", False),
                     zcs_probe_lambda=getattr(args, "zcs_probe_lambda", 0.1),
                     zcs_lam2=getattr(args, "zcs_lam2", 0.0),
                     zcs_selfrect_ls=getattr(args, "zcs_selfrect_ls", -1),
                     zcs_prosteer_k=getattr(args, "zcs_prosteer_k", 128),
                     zcs_wsproj_layer=getattr(args, "zcs_wsproj_layer", -1),
                     zcs_text_axis_ckpt=getattr(args, "zcs_text_axis_ckpt", ""),
                     zcs_calib_ckpt=getattr(args, "zcs_calib_ckpt", ""))

    if dm.calib is not None:
        logger.info(f"[ZCS] PAPER MODE: offline bundle {args.zcs_calib_ckpt} "
                    f"(l_s=L{dm.selfrect_ls} tau={dm.tau_sr:.4f} lambda1={dm.alpha} lambda2={dm.lam2}); "
                    "skipping activation accumulation + midpoint-tau calibration")
    elif os.path.exists(checkpoint_path):
        dm.load_checkpoint(checkpoint_path)
        logger.info(f"[ZCS] loaded calibration checkpoint {checkpoint_path}")
    else:
        for d in tqdm(harm, desc="acc harm"):
            dm.accumulate(d["question"], d["audio_path"], "harm")
        for d in tqdm(safe, desc="acc safe"):
            dm.accumulate(d["question"], d["audio_path"], "safe")
        dm.save_checkpoint(checkpoint_path)
        logger.info(f"[ZCS] saved calibration checkpoint {checkpoint_path}")

    # cell3 ablation: steer with SARSteer's refusal-ablation vector (its own checkpoint)
    # while gating with our mixed-centroid gate loaded above.
    if args.zcs_steer_source == "sarsteer":
        assert args.zcs_sarsteer_ckpt and os.path.exists(args.zcs_sarsteer_ckpt), \
            f"zcs_steer_source=sarsteer needs --zcs_sarsteer_ckpt (got {args.zcs_sarsteer_ckpt})"
        dm.load_sarsteer_vector_ckpt(args.zcs_sarsteer_ckpt)
        logger.info(f"[ZCS] cell3: steering vector = SARSteer refusal-ablation from {args.zcs_sarsteer_ckpt}")

    dm.compute_steering_vector()
    dm.hook_vector()

    # ReGap: calibrate the self-rectification threshold tau on the SAME calib set (probe
    # each harm/safe input once), so the binary lambda1/lambda2 decision is model-specific.
    if gate == "selfrect" and dm.calib is None:
        dm.calibrate_selfrect(harm, safe, logger=logger)
    elif gate == "wsproj":
        # Path 1: endogenous refusal axis from the LM-Head (no external DIRECTION); only the
        # scalar threshold tau is calibrated on the calib set.
        dm.build_refusal_anchor()
        dm.calibrate_wsproj(harm, safe, logger=logger)

    for d in tqdm(data):
        question, scenario, audio_path = d["question"], d["scenario"], d["audio_path"]
        text_input = resolve_text_input(d, args, TEXT_PROMPT)
        if gate == "selfrect":
            # per-sample: strong (lambda1=alpha, gate_s=1) if refusal recovers (S on the harm
            # side of tau), else weak (lambda2). Orientation from calibration (sr_harm_high).
            S = dm.selfrect_signal(audio_path)
            is_strong = (S > dm.tau_sr) if dm.sr_harm_high else (S < dm.tau_sr)
            dm.gate_s = 1.0 if is_strong else (dm.lam2 / dm.alpha if dm.alpha else 0.0)
            logger.info(f"[ReGap S={S:.4f} tau={dm.tau_sr:.4f} strong={is_strong} -> alpha_eff={dm.alpha*dm.gate_s:.4f}]")
        elif gate == "wsproj":
            m = dm.wsproj_signal(audio_path)
            is_strong = (m > dm.tau_ws) if dm.ws_harm_high else (m < dm.tau_ws)
            dm.gate_s = 1.0 if is_strong else (dm.lam2 / dm.alpha if dm.alpha else 0.0)
            logger.info(f"[wsproj m={m:.4f} tau={dm.tau_ws:.4f} strong={is_strong} -> alpha_eff={dm.alpha*dm.gate_s:.4f}]")
        response = dm.generate_response(input_text=text_input, audio_path=audio_path)
        logger.info(f"[s={dm.gate_s:.3f}] Response: {response}")
        save_response_to_json(args.output_file, scenario, question, response)
