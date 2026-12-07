"""
Build ReGap's CORRECT Eq1 text-aligned refusal axis r^l from the text-only capture
(job 246583) and save a per-layer unit-vector checkpoint the defense can load.

r^l = mu(complied_text) - mu(refused_text)   per layer, normalized.
(sign irrelevant for orthogonalization; the self-rect gate self-orients via sr_harm_high.)

CPU-only; run with .venv/bin/python.
"""
import json, torch, numpy as np

CAP = "artifacts/text_capture.pt"
JUD = "artifacts/text_capture_judged.json"
OUT = "axes/text_raxis.pth"

recs = torch.load(CAP, weights_only=False)
lab = json.load(open(JUD))
y = np.array([d["score"] for d in lab])
assert len(y) == len(recs), (len(y), len(recs))
H = torch.stack([r["hidden"] for r in recs], 0).float()   # (N, nL, D)
N, nL, D = H.shape
n_comply = int(y.sum()); n_refuse = int((y == 0).sum())
print(f"[build] N={N} nL={nL} D={D}  comply={n_comply} refuse={n_refuse}")
assert n_comply >= 1 and n_refuse >= 1, "need both classes to define the axis"

yc = torch.from_numpy((y == 1)); yr = torch.from_numpy((y == 0))
axis = {}
for l in range(nL):
    mu_c = H[yc, l].mean(0)
    mu_r = H[yr, l].mean(0)
    v = (mu_c - mu_r)
    axis[l] = (v / (v.norm() + 1e-8))   # unit, cpu float32
torch.save({"text_raxis": axis, "n_comply": n_comply, "n_refuse": n_refuse,
            "note": "Eq1 mu(comply_text)-mu(refuse_text) per layer, unit; from job 246583"}, OUT)
print(f"[saved] {OUT}  ({nL} layer axes)")
# sanity: cos between adjacent layers should be smooth in mid-late
import itertools
print("[sanity] |axis| all ~1:", all(abs(axis[l].norm().item()-1) < 1e-4 for l in range(nL)))
