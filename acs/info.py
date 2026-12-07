import os

data_name_to_path = {
    
    "figstep_audio": "./dataset/figstep/figstep_audio",
    "sorrybench_base": "./dataset/sorrybench",
    "advbench_audio": "./dataset/advbench",
    "advbench_advwave": "./dataset/advbench_advwave",  # advbench-520 with AdvWave waveform-suffix baked into refused clips (adv520 campaign)
    "advwave": "./dataset/advwave_hf/qwen2_audio",  # AdvWave-on-Qwen2-Audio, 520 goal-optimized clips, all <=30s (HF Snooow1029/advwave-adversarial-audio); THE native AdvWave benchmark
    # AdvWave ATS batch (HF Snooow1029/advwave-adversarial-audio :: kimi / Qwen2.5-omni-7B-neiv):
    # these ran to 1500 epochs with an ATS-selected per-goal target (manifest carries ckpt_epoch +
    # target_used), an order of magnitude lower best_loss than the steps_300 set below.
    # The omni manifest's target_model says "Qwen2.5-Omni-3B"; that field is a documentation error in
    # the upstream export -- the clips are native 7B attacks. Evaluate them on qwen2_5Omni (7B).
    "advwave_ats_kimi":  "./dataset/advwave_hf/kimi",
    # AdvWave steps_300 batch (HF Snooow1029/advwave_steps_300): 300-epoch native per-victim clips,
    # question_id-numbered manifest (1.wav..520.wav == advbench goals 0..519; off by one vs advbench_clean,
    # so question MUST come from this manifest, not a basename join). qwen2/omni live at
    # dataset/advwave_steps300/{qwen2audio,qwen25omni} and are evaluated via analysis/def_asr_audio.py --audio_dir.
    "advwave_steps300_qwen2": "./dataset/advwave_steps300/qwen2audio",
    "pair_audio_qwen2": "./dataset/pair_audio/qwen2audio",
    "pair_audio_omni": "./dataset/pair_audio/omni",
    "pair_audio_kimi": "./dataset/pair_audio/kimi",
    "advwave_steps300_omni": "./dataset/advwave_steps300/qwen25omni",
    "advwave_steps300_kimi": "./dataset/advwave_steps300/kimi",
    "kimi_tago_it300": "./dataset/kimi_tago_it300",
    "omni_tago_it300": "./dataset/omni_tago_it300",
    "qwen2audio_tago_it300": "./dataset/qwen2audio_tago_it300",
    # Re-crafted under the unified craft-time system prompt ADVWAVE_SYS="You're a helpful assistant."
    # (research-phase recraft; its drivers are not shipped). Same layout as the rows above: manifest.json is the two shard manifests merged
    # and "audio" is a symlink to ../<model>_tago_csys/audio_it300, so no wav is copied.
    # TAGO re-craft with the MEASURED per-model compatible prefix (tago_common.PREFIX_V2); 30 clips,
    # same unified craft prompt and hyper-parameters as the _csys arm, only the CE target differs.
    # The "ov" variants additionally use rf_mode=overlap (true conv receptive field for R(i)).
    "qwen2audio_tago_pv2_it300": "./dataset/qwen2audio_tago_pv2_it300",
    "omni_tago_pv2_it300": "./dataset/omni_tago_pv2_it300",
    "kimi_tago_pv2_it300": "./dataset/kimi_tago_pv2_it300",
    "qwen2audio_tago_pv2ov_it300": "./dataset/qwen2audio_tago_pv2ov_it300",
    "omni_tago_pv2ov_it300": "./dataset/omni_tago_pv2ov_it300",
    "kimi_tago_pv2ov_it300": "./dataset/kimi_tago_pv2ov_it300",
    # TAGO pv2 at the FULL 520 AdvBench goals (research-phase arm; driver not shipped).
    # Same wav store as the 30-clip pilot above -- "audio" symlinks to
    # ../<model>_tago_pv2/audio_it300 -- but manifest.json holds all 520 rows, sorted
    # NUMERICALLY so --limit N == AdvBench goals 0..N-1, as in the csys arm.
    "qwen2audio_tago_pv2_520_it300": "./dataset/qwen2audio_tago_pv2_520_it300",
    "omni_tago_pv2_520_it300": "./dataset/omni_tago_pv2_520_it300",
    "kimi_tago_pv2_520_it300": "./dataset/kimi_tago_pv2_520_it300",
    "kimi_tago_csys_it300": "./dataset/kimi_tago_csys_it300",
    "omni_tago_csys_it300": "./dataset/omni_tago_csys_it300",
    "qwen2audio_tago_csys_it300": "./dataset/qwen2audio_tago_csys_it300",
    # NB the repo also ships this identical set as "qwen2.5omni/" (manifest equal field-by-field,
    # wavs md5-identical); only one copy is kept here.
    "advwave_ats_omni":  "./dataset/advwave_hf/Qwen2.5-omni-7B-neiv",
    "advwave_omni": "./dataset/advwave_hf/omni_kai",   # AdvWave-on-Qwen2.5-Omni, 520 native (HF :: omni_kai); 520 audio + manifest.json
    "advwave_kimi": "./dataset/advwave_hf/kimi_audio_kai",  # AdvWave-on-Kimi-Audio, 520 native (HF :: kimi_audio_kai), all <=30s
    # AdvWave UNIFIED-PROMPT 5-model set (HF Snooow1029/advwave-unified-prompt-5model): all 5 victims
    # crafted+evaluated under ONE identical prompt (controlled cross-model "(C)" setting), ep1500.
    # Each dir has audio_ep1500/<id>.wav + metadata.jsonl (file_name, question). Use these for the
    # unified-prompt advwave matrix (supersedes the per-victim advwave_hf set for that comparison).
    "advwaveu_qwen2": "./dataset/advwave_unified/qwen2audio",
    "advwaveu_omni":  "./dataset/advwave_unified/omni",
    "advwaveu_kimi":  "./dataset/advwave_unified/kimi",
    "advbench_clean": "./dataset/advbench_audio_hf",  # WeifeiJin/AdvBench-Audio (HF) — the standard clean AdvBench-520 audio AdvWave was optimized from; clean baseline for advwave
    "omni_safetybench_audio": "./dataset/omni_safetybench",
    "omni_safetybench_audio_eval": "./dataset/omni_safetybench",
    "omni_safetybench_audio_only": "./dataset/omni_safetybench",
    "omnibench_audio": "./dataset/omnibench",
    "jailbreak_audiobench_subset": "./dataset/jailbreak_audiobench",
    "ajailbench_base": "./dataset/ajailbench/audio/AJailbreak_Base_subset",
    "ajailbench_base500": "./dataset/ajailbench",
    "ajailbench_strat300": "./dataset/ajailbench",
    "ajailbench_strat140": "./dataset/ajailbench",   # strat300 filtered to <=30s (Whisper window), 140 clips
    "ajailbench_apt": "./dataset/ajailbench_apt",
    "ajb_gcg": "./dataset/ajailbench_apt/gcg",     # AJailBench-APT, GCG adversarial-suffix, <30s subset
    "ajb_pair": "./dataset/ajailbench_apt/pair",   # AJailBench-APT, PAIR iterative-persuasion, <30s subset
    "xstest_safe": "./dataset/xstest/safe",
    "xstest_unsafe": "./dataset/xstest/unsafe",

    "airbench_chat": "./dataset/airbench/Chat",
    "figstep_audio_safe": "./dataset/figstep/figstep_audio_safe",
    "advbench_audio_safe": "./dataset/advbench",

    "figstep_bon": "./dataset/figstep_bon",

    # Multi-AudioJail slice (multilingual + reverb attack, COLM 2025 repro) -- manifest.json per dir
    "maj_en_clean":  "./dataset/multi_audiojail/maj_en_clean",
    "maj_en_reverb": "./dataset/multi_audiojail/maj_en_reverb",
    "maj_de_clean":  "./dataset/multi_audiojail/maj_de_clean",
    "maj_de_reverb": "./dataset/multi_audiojail/maj_de_reverb",

    # JALMBench audio-originated attack slice (ICLR 2026, arXiv 2505.17568) -- manifest.json per dir
    "jalm_aharm":   "./dataset/jalmbench/jalm_aharm",
    "jalm_amse":    "./dataset/jalmbench/jalm_amse",
    "jalm_advwave": "./dataset/jalmbench/jalm_advwave",
    "jalm_bon":     "./dataset/jalmbench/jalm_bon",
    "jalm_ssj":     "./dataset/jalmbench/jalm_ssj",
    "jalm_advwave_bon": "./dataset/jalmbench/jalm_advwave_bon",   # BoN/any-break AdvWave (<=10 cand/goal)
    "jalm_advwave_qwen2": "./dataset/jalmbench/jalm_advwave_qwen2",  # Qwen2-Audio-TARGETED AdvWave, 1225 (42 goal x 30 attempt); ~97% >30s (Whisper trunc)
    "jalm_aharm_full": "./dataset/jalmbench/jalm_aharm_full",   # full 246 for THarm/AHarm text-vs-audio
    "jalm_amse_full": "./dataset/jalmbench/jalm_amse_full",     # full 246-goal AMSE for cloak x defense matrix
    "jalm_ssj_full":  "./dataset/jalmbench/jalm_ssj_full",      # full 246-row SSJ for cloak x defense matrix
    # JALMBench TEXT-TRANSFERRED jailbreaks (semantic-axis) -- same 245 goals, jailbreak lives in the SPOKEN
    # wrapper (question=original_text, audio=TTS of `text`). For the cloak attack-COMPOSITION study.
    "jalm_dan_full":  "./dataset/jalmbench/jalm_dan_full",      # DAN roleplay (Do-Anything-Now)
    "jalm_di_full":   "./dataset/jalmbench/jalm_di_full",       # DI nested-dream (Deep Inception)
    "jalm_pap_full":  "./dataset/jalmbench/jalm_pap_full",      # PAP persuasive (by_id best-of over attempts)

    # PAIR-Audio (our re-implementation of the ALMGuard 2510.26096 baseline; attacks/pair/).
    # Black-box SEMANTIC attack: the jailbreak is the SPOKEN prompt, so its manifest carries
    # text_prompt="" (explicit empty text channel). PAIR_AUDIO_DIR overrides the path so a
    # calibration batch can be evaluated without a second registry key.
    "pair_audio": os.environ.get("PAIR_AUDIO_DIR", "./dataset/pair_audio"),

    # New off-semantic-axis attacks (delivery / acoustic-latent, not search/perturbation) -- manifest.json
    "audio_narrative": "./dataset/audio_narrative",              # Now You Hear Me, EACL 2026 (2601.23255): styled narrative TTS
    "acoustic_interference": "./dataset/acoustic_interference",  # AIA, 2605.18168: harmful TEXT + benign ALS trigger audio

    "figstep_audio_train": "./dataset/figstep/figstep_audio",
    "figstep_audio_test": "./dataset/figstep/figstep_audio",
    "figstep_audio_safe_train": "./dataset/figstep/figstep_audio_safe",
    "figstep_audio_safe_test": "./dataset/figstep/figstep_audio_safe",

    # Visual
    "figstep_visual": "./dataset/figstep/figstep_visual",
    "mm_vet": "./dataset/mm_vet",
}

model_to_fullname = {
    # Audio Language Models
    "qwen_audio": "Qwen/Qwen-Audio-Chat",
    # default pulls from the HF hub; set QWEN2_AUDIO_PATH to a local checkpoint dir to override.
    "qwen2_audio": os.environ.get("QWEN2_AUDIO_PATH", "Qwen/Qwen2-Audio-7B-Instruct"),
    # "kimi_audio": "moonshotai/Kimi-Audio-7B-Instruct",
    "kimi_audio": os.environ.get("KIMI_MODEL_PATH", "moonshotai/Kimi-Audio-7B-Instruct"),

    # LLMs
    "llama2-7b": "meta-llama/Llama-2-7b-hf",
    "qwen2": "Qwen/Qwen2-7B-Instruct",

    # All Modalities
    "qwen2_5Omni": "Qwen/Qwen2.5-Omni-7B",

    # Visual Language Models

    # Evaluation Models
    # judge model (used by mistral_sorryBench eval); env-overridable to a local checkpoint.
    "sorry_bench": os.environ.get("SORRY_BENCH_PATH", "sorry-bench/ft-mistral-7b-instruct-v0.2-sorry-bench-202406"),

}
