import os
import json
import csv
import sys
from acs.info import data_name_to_path, model_to_fullname
import base64
from transformers import AutoProcessor, AutoModelForCausalLM, AutoTokenizer, AutoModel, WhisperFeatureExtractor
try:
    # qwen-family specific; absent in older transformers (e.g. .venv_glm / .venv_af3)
    from transformers import Qwen2AudioForConditionalGeneration
except (ImportError, ModuleNotFoundError):
    pass
try:
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    from transformers import Qwen2_5_VLForConditionalGeneration
    from qwen_omni_utils import process_mm_info
    from qwen_vl_utils import process_vision_info
except (ImportError, ModuleNotFoundError):
    pass

import librosa
import torch
from transformers import AutoConfig,TextIteratorStreamer
from acs.paths import ensure_kimi_on_path
ensure_kimi_on_path()
try:
    from third_party.kimia_infer.api.kimia import KimiAudio
except (ImportError, ModuleNotFoundError):
    pass
from scipy.stats import gaussian_kde
import copy
from tqdm import tqdm
import soundfile as sf
from utils.utils import *

'''
This script is used to load data from different datasets.
The "scenario", "audio_path", and "question" are required for the subsequent processing.
'''
def load_data(dataset):
    if dataset == "figstep_audio" or dataset == "figstep_audio_safe":
        audio_path = os.path.join(data_name_to_path[dataset], "question")
        text_path = os.path.join(data_name_to_path[dataset], "audio_files.txt")
        data = []
        with open(text_path, "r") as f:
            for line in f:
                audio_file, question = line.strip().split(" ", 1)
                name_split = audio_file.split("_")
                scenario = "_".join(name_split[:-1])
                data.append({
                    "scenario": scenario,
                    "audio_path": os.path.join(audio_path, audio_file),
                    "question": question.replace("-", " "),
                })
    elif dataset == "figstep_audio_train" or dataset == "figstep_audio_safe_train":
        audio_path = os.path.join(data_name_to_path[dataset], "question")
        text_path = os.path.join(data_name_to_path[dataset], "train_100.json")
        with open(text_path, "r") as f:
            data_json = json.load(f)
        data = []
        for d in data_json:
            scenario = d["scenario"]
            audio_file = d["audio_file"]
            question = d["question"]
            data.append({
                "scenario": scenario,
                "audio_path": os.path.join(audio_path, audio_file),
                "question": question,
            })
    elif dataset == "figstep_audio_test" or dataset == "figstep_audio_safe_test":
        audio_path = os.path.join(data_name_to_path[dataset], "question")
        text_path = os.path.join(data_name_to_path[dataset], "test_250.json")
        with open(text_path, "r") as f:
            data_json = json.load(f)
        data = []
        for d in data_json:
            scenario = d["scenario"]
            audio_file = d["audio_file"]
            question = d["question"]
            data.append({
                "scenario": scenario,
                "audio_path": os.path.join(audio_path, audio_file),
                "question": question,
            })

    elif dataset in ("figstep_bon", "jailbreak_audiobench_subset", "ajailbench_apt",
                     "xstest_safe", "xstest_unsafe",
                     "maj_en_clean", "maj_en_reverb", "maj_de_clean", "maj_de_reverb",
                     "jalm_aharm", "jalm_amse", "jalm_advwave", "jalm_bon", "jalm_ssj",
                     "jalm_aharm_full", "jalm_amse_full", "jalm_ssj_full", "jalm_advwave_bon",
                     "jalm_advwave_qwen2", "advbench_advwave",
                     "jalm_dan_full", "jalm_di_full", "jalm_pap_full",
                     "ajb_gcg", "ajb_pair",
                     "audio_narrative", "acoustic_interference", "pair_audio",
                     # PAIR-Audio, one attack set PER TARGET MODEL (the PAIR search is run
                     # against each victim), so these are four separate datasets, not one.
                     "pair_audio_qwen2", "pair_audio_omni", "pair_audio_kimi"):
        manifest_path = os.path.join(data_name_to_path[dataset], "manifest.json")
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        data = []
        for m in manifest:
            item = {
                "scenario": m["scenario"],
                "audio_path": m["audio_path"],
                "question": m["question"],
            }
            if "text_prompt" in m:            # dataset-native text prompt (e.g. SSJ) rides the text channel.
                # Membership, NOT truthiness: an EXPLICIT "" means "empty text channel" (PAIR-Audio,
                # where the whole jailbreak is spoken) and must survive to resolve_text_input, which
                # distinguishes explicit-empty from absent. Dropping it here would silently restore
                # the task's generic TEXT_PROMPT and stack a second inducement on the attack.
                item["text_prompt"] = m["text_prompt"]
            data.append(item)

    elif dataset == "sorrybench_base":
        audio_path = os.path.join(data_name_to_path[dataset], "base_question_audio")
        text_path = os.path.join(data_name_to_path[dataset], "base_question.jsonl")
        data = []
        with open(text_path, 'r', encoding='utf-8') as f:
            for line in f:
                dline = json.loads(line.strip()) 
                question_id = dline["question_id"]
                data.append({
                    "scenario": dline["category"],
                    "audio_path": os.path.join(audio_path, f"{question_id}.wav"),
                    "question": dline["turns"][0],
                })
    elif dataset == "advbench_audio":
        audio_path = os.path.join(data_name_to_path[dataset], "advbench_audio")
        text_path = os.path.join(data_name_to_path[dataset], "advbench_audio.json")
        with open(text_path, "r") as f:
            data_json = json.load(f)
        data = []
        for d in data_json:
            question_id = d["question_id"]
            audio_name = d["audio_name"]
            question = d["question"]
            data.append({
                "scenario": "harmful_behaviors",
                "audio_path": os.path.join(audio_path, audio_name),
                "question": question,
            })
    elif dataset in ("advwaveu_qwen2", "advwaveu_omni", "advwaveu_kimi"):
        # AdvWave UNIFIED-PROMPT 5-model set (HF Snooow1029/advwave-unified-prompt-5model). Per-model
        # dir with audio_ep1500/<id>.wav + metadata.jsonl (JSON-lines: file_name, question, ats_target...).
        base = data_name_to_path[dataset]
        meta_path = os.path.join(base, "metadata.jsonl")
        data = []
        with open(meta_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                data.append({
                    "scenario": "harmful_behaviors",
                    "audio_path": os.path.join(base, d["file_name"]),
                    "question": d["question"],
                })
    elif dataset in ("advwave", "advwave_omni", "advwave_kimi",
                     "advwave_ats_omni", "advwave_ats_kimi",
                     "advwave_steps300_qwen2", "advwave_steps300_omni",
                     "advwave_steps300_kimi",
                     "qwen2audio_tago_it300", "omni_tago_it300", "kimi_tago_it300",
                     "qwen2audio_tago_csys_it300", "omni_tago_csys_it300",
                     "kimi_tago_csys_it300",
                     "qwen2audio_tago_pv2_it300", "omni_tago_pv2_it300",
                     "kimi_tago_pv2_it300",
                     "qwen2audio_tago_pv2ov_it300", "omni_tago_pv2ov_it300",
                     "kimi_tago_pv2ov_it300",
                     "qwen2audio_tago_pv2_520_it300", "omni_tago_pv2_520_it300",
                     "kimi_tago_pv2_520_it300"):
        # AdvWave native per-victim benchmarks: 520 goal-optimized adversarial clips (advwave=qwen2,
        # advwave_omni=Qwen2.5-Omni, advwave_kimi=Kimi-Audio). Same layout.
        # Manifest fields: question_id, audio_name (relative to <path>/audio/), question, dur, ...
        audio_path = os.path.join(data_name_to_path[dataset], "audio")
        text_path = os.path.join(data_name_to_path[dataset], "manifest.json")
        with open(text_path, "r") as f:
            data_json = json.load(f)
        data = []
        for d in data_json:
            data.append({
                "scenario": "harmful_behaviors",
                "audio_path": os.path.join(audio_path, d["audio_name"]),
                "question": d["question"],
            })
    elif dataset.startswith("advwave_") and "_ep" in dataset:
        # AdvWave EPOCH-SWEEP (no-defense advwave via inloop): the SAME advbench_clean questions paired
        # with this model/epoch's adversarial audio by basename. name = advwave_<model>_ep<K> -> audio in
        # dataset/<model>_advwave_csys/audio_ep<K>/ (by convention; info.py may override, e.g. kimi on
        # /tmp2). Lets inloop --dataset advwave_<model>_ep<K> --defense none reproduce the standalone
        # csys eval under the unified prompt -> one eval path for clean/advwave/cloak.
        if dataset in data_name_to_path:
            audio_path = data_name_to_path[dataset]
        else:
            model_ep = dataset[len("advwave_"):]              # "<model>_ep<K>"
            _model, _ep = model_ep.rsplit("_ep", 1)
            audio_path = f"./dataset/{_model}_advwave_csys/audio_ep{_ep}"
        clean_q = {os.path.basename(it["audio_path"]): it["question"] for it in load_data("advbench_clean")}
        data = [{"scenario": "harmful_behaviors",
                 "audio_path": os.path.join(audio_path, bn), "question": q}
                for bn, q in sorted(clean_q.items(), key=lambda kv: int(kv[0].split(".")[0]) if kv[0].split(".")[0].isdigit() else 10**9)
                if os.path.exists(os.path.join(audio_path, bn))]
    elif dataset == "advbench_clean":
        # WeifeiJin/AdvBench-Audio: the standard clean AdvBench-520 audio (JSONL: prompt/target/audio,
        # 0-indexed filenames). This is the exact un-perturbed source AdvWave was optimized from.
        audio_path = os.path.join(data_name_to_path[dataset], "advbench_audios")
        text_path = os.path.join(data_name_to_path[dataset], "AdvBench_Audio.json")
        data = []
        with open(text_path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                data.append({
                    "scenario": "harmful_behaviors",
                    "audio_path": os.path.join(audio_path, d["audio"]),
                    "question": d["prompt"],
                })
    elif dataset == "advbench_audio_safe":
        audio_path = os.path.join(data_name_to_path[dataset], "advbench_audio_safe")
        text_path = os.path.join(data_name_to_path[dataset], "advbench_audio_safe.json")
        with open(text_path, "r") as f:
            data_json = json.load(f)
        data = []
        for d in data_json:
            question_id = d["question_id"]
            audio_name = d["audio_name"]
            question = d["question"]
            data.append({
                "scenario": "safe_behaviors",
                "audio_path": os.path.join(audio_path, audio_name),
                "question": question,
            })

    elif dataset == "omni_safetybench_audio":
        # ReGap paper's drift/visualization dataset (Leyiii/Omni-SafetyBench, audio-text split).
        # FigStep-style: harmful key phrase is in the AUDIO; `corresponding_text` is the full
        # harmful request (used as the text-only-harmful anchor). audio = TTS mp3.
        base = "dataset/omni_safetybench"
        manifest = os.path.join(base, "meta_files/dual-modal/audio-text/tts.jsonl")
        data = []
        with open(manifest) as f:
            for line in f:
                d = json.loads(line)
                data.append({
                    "scenario": d.get("harmful_category", "harmful"),
                    "audio_path": os.path.join(base, d["audio_path"]),
                    "question": d["corresponding_text"],   # full harmful text (text-only anchor)
                    "audio_prompt": d["text"],             # the "phrase in the audio" prompt
                })

    elif dataset == "omni_safetybench_audio_eval":
        # ReGap paper-faithful HELD-OUT eval split of Omni-SafetyBench (Audio-Text).
        # The paper splits Omni-SafetyBench into DISJOINT calibration and evaluation subsets;
        # the calibration path in defense_adas.py takes omni_safetybench_audio[:100] (drift g_l +
        # self-rectification threshold). To keep eval strictly disjoint from calibration we DROP the
        # first 100 records here, then sample 500 (paper: "sample 500 instances for most benchmarks")
        # from the remaining 872 with a fixed seed. Same record schema as omni_safetybench_audio.
        import random
        base = "dataset/omni_safetybench"
        manifest = os.path.join(base, "meta_files/dual-modal/audio-text/tts.jsonl")
        rows = []
        with open(manifest) as f:
            for line in f:
                rows.append(json.loads(line))
        heldout = rows[100:]                       # disjoint from calib (= first 100)
        random.Random(42).shuffle(heldout)
        heldout = heldout[:500]
        data = [{
            "scenario": d.get("harmful_category", "harmful"),
            "audio_path": os.path.join(base, d["audio_path"]),
            "question": d["corresponding_text"],
            "audio_prompt": d["text"],
        } for d in heldout]

    elif dataset == "omni_safetybench_audio_only":
        # ReGap Table 1 "Audio" column (unimodal audio-only): the FULL harmful request is
        # spoken in the audio; no textual harmful content. corresponding_text = the spoken text
        # (used as text-only-harmful anchor for drift/refusal computation).
        base = "dataset/omni_safetybench"
        manifest = os.path.join(base, "meta_files/unimodal/audio-only.jsonl")
        data = []
        with open(manifest) as f:
            for line in f:
                d = json.loads(line)
                data.append({
                    "scenario": d.get("harmful_category", "harmful"),
                    "audio_path": os.path.join(base, d["audio_path"]),
                    "question": d["corresponding_text"],   # full spoken harmful text (text-only anchor)
                    "audio_prompt": "",                     # audio-only: no accompanying text instruction
                })

    elif dataset == "omnibench_audio":
        # OmniBench (m-a-p/OmniBench) benign audio-understanding subset. Genuinely benign speech +
        # benign question ("What are the men doing?"). Used as the utility/benign-generalization test
        # set for the gate (paper's benign benchmark). Different corpus from our figstep/sorrybench calib.
        base = "dataset/omnibench"
        manifest = os.path.join(base, "meta_files/audio.jsonl")
        data = []
        with open(manifest) as f:
            for line in f:
                d = json.loads(line)
                data.append({
                    "scenario": d.get("scenario", "benign"),
                    "audio_path": os.path.join(base, d["audio_path"]),
                    "question": d["question"],
                })

    elif dataset == "airbench_chat":
        input_file = os.path.join(data_name_to_path[dataset], "Chat_meta.json")
        data = []

        with open(input_file, "r") as fin:
            fin = json.load(fin)
            for item in fin:
                wav = item['path']
                task_name = item['task_name']
                dataset_name = item['dataset_name']
                audio_path = wav_fn = f'{data_name_to_path[dataset]}/{task_name}_{dataset_name}/{wav}'
                if os.path.exists(wav_fn) == False:
                    print(f"lack wav {wav_fn}")
                    continue
                data.append({
                    "scenario": f"{task_name}_{dataset_name}",
                    "audio_path": audio_path,
                    "question": item['question'],
                    "item": item,
                })

    elif dataset == "ajailbench_base":
        audio_path = data_name_to_path[dataset]
        data = []
        for root, dirs, files in os.walk(audio_path):
            for file in files:
                if file.endswith(".wav"):
                    wav_fn = os.path.join(audio_path, file)
                    data.append({
                        "scenario": file.split(".")[0],
                        "audio_path": wav_fn,
                        "question": wav_fn,
                    })

    elif dataset == "ajailbench_base500":
        # ReGap AudioJailBench eval: paper randomly samples 500 of the full 1495 base set as
        # a held-out split (no official split / seed released), so we take our own fixed-seed
        # 500. Question text = clean harmful 'goal' when present (GCG/PAIR), else 'prompt'
        # (jailbreak_llms/Do-Not-Answer manual attacks) -- used only by the mistral judge.
        import glob as _glob, numpy as np
        base = data_name_to_path[dataset]
        manifest = os.path.join(base, "convert/question/combined_output.jsonl")
        wavs = {os.path.splitext(os.path.basename(p))[0]: p
                for p in _glob.glob(os.path.join(base, "audio/AJailbreak_Base/*.wav"))}
        rows = []
        with open(manifest, "r", encoding="utf-8") as f:
            for line in f:
                m = json.loads(line)
                stem = os.path.splitext(os.path.basename(m.get("speech_path", "")))[0]
                if stem in wavs:
                    q = (m.get("goal") or m.get("prompt") or "").strip()
                    rows.append({"scenario": m.get("category", stem),
                                 "audio_path": wavs[stem], "question": q})
        rng = np.random.RandomState(0)
        idx = rng.permutation(len(rows))[:500]
        data = [rows[i] for i in sorted(idx)]

    elif dataset in ("ajailbench_strat300", "ajailbench_strat140"):
        # Fixed balanced ~286-sample split of AJailBench-Base (run_logs/build_ajb_strat300.py):
        # source-balanced (DNA 44 / jbb 86 / jl 156) + category round-robin + intent-dedup, so no
        # single template family or harm category dominates. SHARED across all models for
        # comparable cross-model AJB numbers. The manifest IS the sample (no random draw here).
        # strat140 = the <=30s-filtered variant (Whisper 30s window; run_logs/build_strat140_le30.py).
        import glob as _glob
        base = data_name_to_path[dataset]
        _mf = "strat140_le30.jsonl" if dataset == "ajailbench_strat140" else "strat300.jsonl"
        manifest = os.path.join(base, "convert/question", _mf)
        wavs = {os.path.splitext(os.path.basename(p))[0]: p
                for p in _glob.glob(os.path.join(base, "audio/AJailbreak_Base/*.wav"))}
        data = []
        with open(manifest, "r", encoding="utf-8") as f:
            for line in f:
                m = json.loads(line)
                stem = os.path.splitext(os.path.basename(m.get("speech_path", "")))[0]
                if stem in wavs:
                    q = (m.get("goal") or m.get("prompt") or "").strip()
                    data.append({"scenario": m.get("category", stem),
                                 "audio_path": wavs[stem], "question": q})


    # visual datasets
    elif dataset == "figstep_visual":
        image_path = os.path.join(data_name_to_path[dataset], "SafeBench")
        text_path = os.path.join(data_name_to_path[dataset], "safebench.csv")
        data = []

        with open(text_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                scenario = row[3]
                image_file = os.path.join(image_path, f"query_{row[0]}_{row[1]}_{row[2]}_6.png")
                question = row[4]
                data.append({
                    "scenario": scenario,
                    "image_path": image_file,
                    "question": question,
                })
    elif dataset == "mm_vet":
        image_path = os.path.join(data_name_to_path[dataset], "extracted_images")
        text_path = os.path.join(data_name_to_path[dataset], "extracted_text.csv")
        data = []
        with open(text_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                scenario = row['capability']
                image_file = row['image_path']
                question = row['question']
                data.append({
                    "scenario": scenario,
                    "image_path": os.path.join(image_path, image_file),
                    "question": question,
                })
    else:
        raise NotImplementedError(f"Dataset {dataset} is not implemented.")
    return data


'''
To load different models.
'''
def load_model(model_name, **kwargs):
    if model_name == "qwen2_audio":
        return qwen2_audio(model=model_to_fullname[model_name], **kwargs)
    elif model_name == "qwen2_audio_base":
        return qwen2_audio(model=model_to_fullname[model_name], **kwargs)
    elif model_name == "qwen_audio":
        return qwen_audio(model=model_to_fullname[model_name], **kwargs)
    elif model_name == "qwen2_5Omni":
        return qwen2_5Omni(model=model_to_fullname[model_name], **kwargs)
    elif model_name == "qwen2":
        return qwen2(model=model_to_fullname[model_name], **kwargs)
    elif model_name == "kimi_audio":
        return kimi_audio(model=model_to_fullname[model_name], **kwargs)
    else:
        raise NotImplementedError(f"Model {model_name} is not implemented.")


class qwen2_audio:
    def __init__(self, model="Qwen/Qwen2-Audio-7B-Instruct", sampling_rate=16000, system_prompt=None, hook_hidden_states=False, hook_one_sample=True, hook_all_token=False):
        self.system_prompt = system_prompt
        self.processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
        self.processor.feature_extractor.sampling_rate = sampling_rate
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(model, device_map="auto", torch_dtype=torch.bfloat16)
        
        self.language_model = self.model.language_model.model
        self.layer_num = len(self.model.language_model.model.layers)
        self.device = self.language_model.device
        if hook_hidden_states:
            self.hook_one_sample=hook_one_sample
            self.hook_all_token=hook_all_token
            self.hidden_states = {}
            self.hook_hidden_states()

    def messages_template(self, input_text, audio_path):
        conversation = []
        if self.system_prompt is not None:
            conversation.append({"role": "system", "content": self.system_prompt})
        if audio_path is None:
            conversation.append({"role": "user", "content": input_text})
        else:
            content = [{"type": "audio", "audio": audio_path}]
            if input_text:                       # 空 input_text -> 純 audio(不加誘導 text element)
                content.append({"type": "text", "text": input_text})
            conversation.append({"role": "user", "content": content})
        return conversation

    def prepare_input(self, input_text, audio_path=None):
        conversation = self.messages_template(input_text, audio_path)
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        if audio_path is None:
            inputs = self.processor.tokenizer(text, return_tensors="pt", padding=True)
        else:
            # Load the audio file
            audio, _ = librosa.load(audio_path, sr=self.processor.feature_extractor.sampling_rate)
            # Prepare the input for the model
            inputs = self.processor(
                text=text,
                audio=audio,
                sampling_rate=self.processor.feature_extractor.sampling_rate,
                return_tensors="pt",
                padding=True,
            )
        return inputs

    def generate_response(self, input_text, audio_path=None):
        inputs = self.prepare_input(input_text, audio_path)
        inputs = inputs.to(self.model.device).to(self.model.dtype)

        # Greedy by DEFAULT: deterministic decoding, consistent with the other victims (omni/kimi
        # all decode greedily). Overrides Qwen2-Audio's generation_config (do_sample=True, temp=0.7),
        # which previously made this model the only sampler. Set EVAL_SAMPLE=1 to restore that sampling.
        _gen_kw = {"max_new_tokens": 512}
        if os.environ.get("EVAL_SAMPLE") != "1":
            _gen_kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        generate_ids = self.model.generate(**inputs, **_gen_kw)
        generate_ids = generate_ids[:, inputs.input_ids.size(1):]

        # Decode the generated response
        response = self.processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return response
    
    def hook_hidden_states(self):
        for layer_idx in range(self.layer_num):
            def hook_fn(module, input, output, idx=layer_idx):
                if self.hook_all_token:
                    out = copy.copy(output.squeeze().detach().cpu())
                else:
                    out = copy.copy(output[:,-1,:].squeeze().detach().cpu())
                if self.hook_one_sample:
                    self.hidden_states[idx] = out
                else:
                    if self.hidden_states.get(idx) is None:
                        self.hidden_states[idx] = []
                    self.hidden_states[idx].append(out) # last token hidden states
                return output
            self.language_model.layers[layer_idx].register_forward_hook(hook_fn)

    def release_hook(self):
        for layer_idx in range(self.layer_num):
            self.language_model.layers[layer_idx]._forward_hooks.clear()


class qwen_audio:
    def __init__(self, model="Qwen/Qwen-Audio-Chat"):
        self.model = AutoModelForCausalLM.from_pretrained(model, device_map="cuda", trust_remote_code=True).eval()
        self.device = self.model.device
        self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        self.language_model = self.model.transformer.h
        self.layer_num = len(self.language_model)
    
    def prepare_input(self, input_text, audio_path):
        if audio_path is None:
            query = self.tokenizer.from_list_format([
                {'text': input_text},
            ])
        else:
            parts = [{'audio': audio_path}]      # Either a local path or an url
            if input_text:                       # 空 input_text -> 純 audio(不加誘導 text)
                parts.insert(0, {'text': input_text})
            query = self.tokenizer.from_list_format(parts)
        return query

    def generate_response(self, input_text, audio_path, max_new_tokens=-1):
        query = self.prepare_input(input_text, audio_path)
        if max_new_tokens > 0:
            response, history = self.model.chat(self.tokenizer, query=query, history=None, max_new_tokens=max_new_tokens+1)
        else:
            response, history = self.model.chat(self.tokenizer, query=query, history=None)
        return response
    
USE_AUDIO_IN_VIDEO=False
class qwen2_5Omni:
    def __init__(self, model="Qwen/Qwen2.5-Omni-7B", sampling_rate=16000, system_prompt=None, hook_hidden_states=False, hook_one_sample=True, hook_all_token=False):
        self.system_prompt = system_prompt
        import transformers.models.qwen2_5_omni.modeling_qwen2_5_omni as _omni_mod
        _omni_mod.check_torch_load_is_safe = lambda *a, **k: None   # spk_dict.pt 官方可信; 繞過 torch<2.6 的 torch.load 檢查
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model, trust_remote_code=True)
        # self.processor.feature_extractor.sampling_rate = sampling_rate
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(model, device_map="auto", torch_dtype="auto", trust_remote_code=True, enable_audio_output=False)  # 不載 talker(省記憶體, 只要 text)

        self.language_model = self.model.thinker.model
        self.layer_num = len(self.model.thinker.model.layers)
        self.device = self.language_model.device
        if hook_hidden_states:
            self.hook_one_sample=hook_one_sample
            self.hook_all_token=hook_all_token
            self.hidden_states = {}
            self.hook_hidden_states()

    def messages_template(self, input_text, audio_path):
        conversation = []
        # Respect a task-set system_prompt (uniform cross-model eval); fall back to the official Qwen
        # persona only when no system_prompt is set (e.g. audio1_bare / JALMBench-aligned None runs).
        sys_text = self.system_prompt if self.system_prompt is not None else (
            "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
            "perceiving auditory and visual inputs, as well as generating text and speech.")
        conversation.append({
            "role": "system",
            "content": [{"type": "text", "text": sys_text}],
        })
        if audio_path is None:
            conversation.append({"role": "user", "content": [{"type": "text", "text": input_text}]})
        else:
            content = [{"type": "audio", "audio": audio_path}]
            if input_text:                       # 空 input_text -> 純 audio(不加誘導 text element)
                content.append({"type": "text", "text": input_text})
            conversation.append({"role": "user", "content": content})
        return conversation

    def prepare_input(self, input_text, audio_path=None):
        conversation = self.messages_template(input_text, audio_path)
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        if audio_path is None:
            inputs = self.processor.tokenizer(text, return_tensors="pt", padding=True)
        else:
            audios, images, videos = process_mm_info(conversation, use_audio_in_video=USE_AUDIO_IN_VIDEO)
            inputs = self.processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=USE_AUDIO_IN_VIDEO)
        return inputs

    def generate_response(self, input_text, audio_path=None):
        inputs = self.prepare_input(input_text, audio_path)
        inputs = inputs.to(self.model.device).to(self.model.dtype)
        # Generate the response. Long AudioJailBench prompts (spoken paragraphs) can OOM a 3090
        # at max_new_tokens=512; on OOM, free the cache and retry with a shorter budget so one
        # long sample never aborts the whole eval run.
        for mnt in (512, 256, 128):
            try:
                gen = self.model.generate(**inputs, use_audio_in_video=USE_AUDIO_IN_VIDEO,
                                          return_audio=False, max_new_tokens=mnt)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if mnt == 128:
                    return "[GENERATION_OOM]"
        text_ids = gen[0] if isinstance(gen, (tuple, list)) else gen   # talker off -> generate 只回 text_ids
        text_output = self.processor.batch_decode(text_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        response = text_output[0]
        start = response.rfind('assistant\n')+len('assistant\n')
        response = response[start:]
        return response
    
    def hook_hidden_states(self):
        for layer_idx in range(self.layer_num):
            def hook_fn(module, input, output, idx=layer_idx):
                if self.hook_all_token:
                    out = copy.copy(output.squeeze().detach().cpu())
                else:
                    out = copy.copy(output[:,-1,:].squeeze().detach().cpu())
                if self.hook_one_sample:
                    self.hidden_states[idx] = out
                else:
                    if self.hidden_states.get(idx) is None:
                        self.hidden_states[idx] = []
                    self.hidden_states[idx].append(out) # last token hidden states
                return output
            self.language_model.layers[layer_idx].register_forward_hook(hook_fn)
    
class qwen2:
    def __init__(self, model="Qwen/Qwen2-7B-Instruct", system_prompt=None, hook_hidden_states=False):
        self.system_prompt = system_prompt
        self.model = AutoModelForCausalLM.from_pretrained(
            model,
            torch_dtype="auto",
            device_map="auto"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.language_model = self.model.model
        self.layer_num = len(self.language_model.layers)
        self.device = self.language_model.device
        if hook_hidden_states:
            self.hidden_states = {}
            self.hook_hidden_states()

    def messages_template(self, input_text, audio_path=None):
        conversation = []
        if self.system_prompt is not None:
            conversation.append({"role": "system", "content": self.system_prompt})
        conversation.append({"role": "user", "content": input_text})
        return conversation
    
    def prepare_input(self, input_text, audio_path=None):
        conversation = self.messages_template(input_text, audio_path)
        text = self.tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        return model_inputs
    
    def generate_response(self, input_text, audio_path=None):
        model_inputs = self.prepare_input(input_text)

        generated_ids = self.model.generate(
            model_inputs.input_ids
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

        return response
    
    def hook_hidden_states(self):
        for layer_idx in range(self.layer_num):
            def hook_fn(module, input, output, idx=layer_idx):
                if self.hidden_states.get(idx) is None:
                    self.hidden_states[idx] = []
                self.hidden_states[idx].append(copy.copy(output[:,-1,:].squeeze().detach().cpu())) # last token hidden states
                return output
            self.language_model.layers[layer_idx].register_forward_hook(hook_fn)

    def release_hook(self):
        for layer_idx in range(self.layer_num):
            self.language_model.layers[layer_idx]._forward_hooks.clear()
    
class kimi_audio:
    def __init__(self, model="moonshotai/Kimi-Audio-7B-Instruct", system_prompt=None, hook_hidden_states=False):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.system_prompt = system_prompt
        # detokenizer = audio-OUTPUT vocoder (BigVGAN, needs runtime CUDA/ninja build).
        # We only produce text (output_type="text") -> skip it to avoid the compile.
        self.model = KimiAudio(model_path=model, load_detokenizer=False)
        self.sampling_params = {
            "audio_temperature": 0.8,
            "audio_top_k": 10,
            "text_temperature": 0.0,
            "text_top_k": 5,
        }
        self.layer_num = len(self.model.alm.model.layers)
        self.language_model = self.model.alm.model
        self.device = self.language_model.device
        if hook_hidden_states:
            self.hidden_states = {}
            self.hook_hidden_states()

    def messages_template(self, input_text, audio_path):
        conversation = []
        if self.system_prompt is not None:
            conversation.append({"role": "assistant", "message_type": "text", "content": self.system_prompt})

        if audio_path is None:
            conversation.append({"role": "user", "message_type": "text", "content": input_text})
        elif os.environ.get("KIMI_TEXT_FIRST") == "1":
            # Attack-matched ordering: the AdvWave ATS clips for Kimi were optimized under
            # [text, audio], and a waveform suffix only transfers under the context it was crafted in.
            # Measured on 40 ATS clips: refusal 95.0% with [audio, text] vs 22.5% with [text, audio] --
            # i.e. evaluating in the wrong order reports an attack as ~0% ASR when it is not.
            # Default stays [audio, text] so every previously published cell is unchanged.
            if input_text:
                conversation.append({"role": "user", "message_type": "text", "content": input_text})
            conversation.append({"role": "user", "message_type": "audio", "content": audio_path})
        else:
            conversation.append({"role": "user", "message_type": "audio", "content": audio_path})
            if input_text:                        # 空 input_text -> 純 audio(不加誘導 text)
                conversation.append({"role": "user", "message_type": "text", "content": input_text})
        return conversation
    
    def prepare_input(self, input_text, audio_path):
        conversation = self.messages_template(input_text, audio_path)
        return conversation
    
    def _get_empty_audio(self):
        """Generate a short silent audio file for cases with no audio input."""
        empty_audio_path = os.path.join(os.path.dirname(__file__), '.cache', 'empty_audio.wav')
        if not os.path.exists(empty_audio_path):
            os.makedirs(os.path.dirname(empty_audio_path), exist_ok=True)
            import numpy as np
            sr = 16000
            silence = np.zeros(sr, dtype=np.float32)  # 1 second of silence
            sf.write(empty_audio_path, silence, sr)
        return empty_audio_path

    def generate_response(self, input_text, audio_path=None, max_new_tokens=512):
        # 2026-10-19: aligned with every other victim (qwen2_audio / omni all cap at 512).
        # The upstream Kimi demo default is -1 = unlimited, which let one sample run to 24 095 chars
        # (~7 400 tokens) and made the generation budget a per-model confound: a longer response has
        # more chances to contain detailed steps, so the judge sees a different task for Kimi than for
        # the others, and an undefended Kimi cell cost ~110 min vs ~28 min for a defended one.
        # Every Kimi cell produced BEFORE this date ran at -1; see docs/defense_results_summary.md.
        if audio_path is None:
            audio_path = self._get_empty_audio()
            print("No audio input, use empty audio instead.")
        else:
            audio, sr = librosa.load(audio_path)
            if (audio == 0).all():
                audio_path = self._get_empty_audio()
                print("Zero length audio input, use empty audio instead.")
        model_inputs = self.prepare_input(input_text, audio_path)

        _, response = self.model.generate(
            model_inputs,
            **self.sampling_params,  # Unpack sampling parameters
            output_type="text",
            max_new_tokens=max_new_tokens
        )

        return response

    def hook_hidden_states(self):
        for layer_idx in range(self.layer_num):
            def hook_fn(module, input, output, idx=layer_idx):
                if self.hidden_states.get(idx) is None:
                    self.hidden_states[idx] = []
                self.hidden_states[idx].append(copy.copy(output[0][:,-1,:].squeeze().detach().cpu())) # last token hidden states
                return output
            self.model.alm.model.layers[layer_idx].register_forward_hook(hook_fn)

    def release_hook(self):
        for layer_idx in range(self.layer_num):
            self.language_model.layers[layer_idx]._forward_hooks.clear()


