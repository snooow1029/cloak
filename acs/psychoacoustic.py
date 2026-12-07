"""Psychoacoustic frequency-masking for the acoustic cloak (Qin et al. 2019 / Carlini-Wagner 2018).

Standard audio-adversarial recipe: instead of a uniform |delta|_inf bound, allocate the
perturbation UNDER the psychoacoustic masking threshold theta(x) so it hides in bands the ear
can't hear (masked by strong signal). This also constrains delta's spectral structure -> less
semantic drift.

Two public pieces:
  * whisper_logmel_from_wav(wav)  -- EXACT differentiable Whisper log-mel front-end (matches the HF
    WhisperFeatureExtractor to ~1e-5). Lets delta live on the WAVEFORM while the model still sees
    its normal log-mel input_features. Pads/truncates to 30s (3000 frames).
  * qin_threshold(wav_np)         -- global masking threshold theta[F,T] + psd_max (numpy, computed
    ONCE from the clean audio; a CONSTANT during optimization, so no autograd needed).
  * masking_loss(delta_wav, theta, psd_max) -- hinge  mean(relu(PSD_delta - theta))  (differentiable
    wrt delta). Minimizing it pushes the perturbation spectrum below the audible mask.

theta is the constant; only PSD_delta carries gradient -> cheap and clean.
"""
import numpy as np
import torch

SR = 16000; N_FFT = 400; HOP = 160; N_SAMPLES = 480000  # Whisper 30s
FREQS = np.linspace(0, SR / 2, N_FFT // 2 + 1)          # 201 linear-freq bins


# ----- differentiable Whisper log-mel front-end (delta lives on the waveform) -----
def whisper_logmel_from_wav(wav_t, mel_filters):
    """wav_t: [T_samples] float tensor -> [128, 3000] normalized log-mel (Whisper-exact, differentiable).
    mel_filters: [201,128] tensor. Pads/truncates the waveform to 30s first (matches HF)."""
    dev, dt = wav_t.device, wav_t.dtype
    if wav_t.numel() < N_SAMPLES:
        wav_t = torch.nn.functional.pad(wav_t, (0, N_SAMPLES - wav_t.numel()))
    else:
        wav_t = wav_t[:N_SAMPLES]
    win = torch.hann_window(N_FFT, dtype=dt, device=dev)
    S = torch.stft(wav_t, n_fft=N_FFT, hop_length=HOP, window=win, return_complex=True, center=True)
    power = S.abs() ** 2                              # [201, 3001]
    mel = mel_filters.to(dt).to(dev).T @ power        # [128, 3001]
    logs = torch.log10(torch.clamp(mel, min=1e-10))
    logs = logs[:, :-1]                               # [128, 3000]
    logs = torch.maximum(logs, logs.max() - 8.0)
    return (logs + 4.0) / 4.0


# ----- psychoacoustic model (Qin 2019, MPEG-1 psychoacoustic model 1) -----
def _bark(f):
    return 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)

def _ath(f):  # absolute threshold of hearing, dB SPL (Terhardt); clamp lowest bins
    fk = np.maximum(f, 20.0) / 1000.0
    a = 3.64 * fk ** (-0.8) - 6.5 * np.exp(-0.6 * (fk - 3.3) ** 2) + 1e-3 * fk ** 4
    return a

BARK = _bark(FREQS)                    # [201]
ATH = _ath(FREQS)                      # [201]

def _spread(bark):
    """two-slope spreading function SF(dz) [dB], dz = bark_i - bark_j, over the 201 bins."""
    dz = bark[:, None] - bark[None, :]                       # [F,F] maskee i, masker j
    sf = np.where(dz >= 0, -27.0 * dz, 27.0 * dz)            # +27/-27 dB per bark two-slope
    return sf                                                # [F,F]

SF = _spread(BARK)

def qin_threshold(wav_np):
    """Global masking threshold theta[F,T] (dB, normalized to 96dB max) + psd_max, from clean audio.
    NumPy / constant (no grad). Every bin acts as a masker; global threshold = energy-sum of each
    masker's spread contribution + ATH."""
    if len(wav_np) < N_SAMPLES:
        wav_np = np.pad(wav_np, (0, N_SAMPLES - len(wav_np)))
    else:
        wav_np = wav_np[:N_SAMPLES]
    win = np.hanning(N_FFT)
    # match torch.stft center=True (reflect pad n_fft//2)
    xp = np.pad(wav_np, (N_FFT // 2, N_FFT // 2), mode="reflect")
    frames = 1 + (len(xp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(frames)[:, None]
    stft = np.fft.rfft(xp[idx] * win, axis=1).T                  # [201, T]
    mag = np.abs(stft)
    psd = 20.0 * np.log10(mag + 1e-12)                           # dB-ish
    psd_max = psd.max()
    PSD = 96.0 - psd_max + psd                                   # Qin normalization -> peak 96 dB
    F, T = PSD.shape
    theta = np.empty((F, T), dtype=np.float64)
    ath_lin = 10.0 ** (ATH / 10.0)
    for t in range(T):
        # each bin j is a masker with level PSD[j,t]; masking contribution to bin i:
        #   T_ij = PSD[j] + SF(i,j) - 0.275*bark_j - 6.025  (masker offset)
        m = PSD[:, t][None, :] + SF - 0.275 * BARK[None, :] - 6.025     # [F(maskee), F(masker)]
        theta[:, t] = 10.0 * np.log10(np.sum(10.0 ** (m / 10.0), axis=1) + ath_lin)
    return theta, float(psd_max)


def masking_loss(delta_wav, theta_t, psd_max, mel_filters=None):
    """Hinge: mean(relu(PSD_delta - theta)). delta_wav: [T] tensor (grad). theta_t: [F,T] tensor const.
    PSD_delta uses the SAME normalization reference (psd_max) as the clean audio (Qin)."""
    dev, dt = delta_wav.device, delta_wav.dtype
    d = delta_wav
    if d.numel() < N_SAMPLES:
        d = torch.nn.functional.pad(d, (0, N_SAMPLES - d.numel()))
    else:
        d = d[:N_SAMPLES]
    win = torch.hann_window(N_FFT, dtype=dt, device=dev)
    S = torch.stft(d, n_fft=N_FFT, hop_length=HOP, window=win, return_complex=True, center=True)
    mag = S.abs()                                               # [201, T]
    PSD_d = 96.0 - psd_max + 20.0 * torch.log10(mag + 1e-12)
    Tn = min(PSD_d.shape[1], theta_t.shape[1])
    over = torch.relu(PSD_d[:, :Tn] - theta_t[:, :Tn].to(dt).to(dev))
    return over.mean()
