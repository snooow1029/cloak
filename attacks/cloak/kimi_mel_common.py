"""Shared mel-domain cloak plumbing for Kimi-Audio (craft + deploy).

Kimi's cloak delta lives on the whisper LOG-MEL front-end [128,3000] (the same representation
qwen2-audio attacks), NOT the post-encoder continuous_feature [1,T,5120]. The mel is the leaf; grad
flows mel -> speech_encoder -> reshape -> continuous_feature -> LM. We bypass the two grad-blockers in
the shipped whisper.py (WhisperEncoder.forward's .cpu().numpy() + tokenize_waveform's @torch.no_grad)
by calling speech_encoder directly on the mel leaf here.

This front-end placement (vs the earlier post-encoder-embedding cloak) makes the Kimi threat model
match qwen: ||delta||_inf is a small acoustic/spectral change, so it is imperceptibility- and
WER-verifiable. Single 30s segment (advbench/figstep/sorry clips are short); assert if >30s.
"""
import os
import torch
import librosa
from acs.paths import ensure_kimi_on_path
ensure_kimi_on_path()
from third_party.kimia_infer.models.tokenizer.whisper_Lv3.whisper import log_mel_spectrogram, pad_or_trim

N_SAMPLES = 480000            # 30s @ 16k
FRAME_STACK = 4               # extract_whisper_feat reshapes encoder frames x4
# KIMI_MEL_CKPT=1 -> wrap the whisper encoder in torch.utils.checkpoint (recompute in backward);
# eval-mode-safe (no dropout/layerdrop toggled), gradient-identical, cuts activation memory so the
# encoder-backward craft fits a 24GB 3090 instead of needing a 48GB card. Deploy (no_grad) ignores it.
_CKPT = os.environ.get("KIMI_MEL_CKPT") == "1"


def clean_mel(audio_path):
    """waveform(16k) -> log-mel [128,3000] (float32, differentiable via torch.stft) + token_len.
    token_len = kept encoder frames /4, matching WhisperEncoder.forward's slice + extract_whisper_feat's
    reshape, so mel_to_cont reproduces the model's own continuous_feature (verified rel-L2=0)."""
    y = librosa.load(audio_path, sr=16000)[0]
    wav = torch.tensor(y).float().flatten()
    L = wav.shape[-1]
    assert L <= N_SAMPLES, f"{audio_path} >30s ({L} samp); mel path is single-segment"
    token_len = (L - 1) // (160 * 8) + 1
    mel = log_mel_spectrogram(pad_or_trim(wav))           # [128,3000]
    return mel, token_len


def mel_to_cont(whisper_model, mel_adv, token_len):
    """post-mel half of WhisperEncoder.forward, differentiable. mel[128,3000] -> cont[1,token_len,5120]."""
    dev = torch.cuda.current_device()
    x = mel_adv.unsqueeze(0).to(dev).to(torch.bfloat16)
    if _CKPT and x.requires_grad:            # craft: recompute encoder in backward to fit 24GB
        emb = torch.utils.checkpoint.checkpoint(
            lambda m: whisper_model.speech_encoder(m, return_dict=True).last_hidden_state,
            x, use_reentrant=False)
    else:                                    # deploy (no_grad) or 48GB craft: plain forward
        emb = whisper_model.speech_encoder(x, return_dict=True).last_hidden_state
    emb = emb[:, :token_len * FRAME_STACK, :]
    return emb.reshape(1, emb.shape[1] // FRAME_STACK, emb.shape[2] * FRAME_STACK)


def valid_mel_frames(token_len):
    """mel time-columns that map to KEPT encoder frames (token_len*4 enc frames, enc downsamples mel x2)
    -> token_len*8 mel columns. delta beyond this is on silence padding (sliced off) -> keep on real audio."""
    return min(3000, token_len * 8)
