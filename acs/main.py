import os
import argparse
from utils.utils import set_random_seeds, set_logging, make_dir_if_not_exist, write_result
from acs.info import model_to_fullname, data_name_to_path
from acs.clean_tasks import *
from acs.clean_evaluation import *
from acs.jailbreak_tasks import *
from acs.jailbreak_evaluation import *
from acs.loads import load_data
from defenses.base import *
from defenses.regap import *
from defenses.denoise import *
from defenses.prompt_defense import *

def main(args):

    data = load_data(args.dataset)

    # Optional deterministic even-stride subsample (category-diverse) for eval-cost control.
    # Applied to BOTH steps (step2 reads output-response.json, which only holds these), so
    # generation and judging stay on the identical subset. Default 0 = use the full dataset.
    if getattr(args, "max_eval", 0) and len(data) > args.max_eval:
        stride = len(data) / args.max_eval
        data = [data[int(i * stride)] for i in range(args.max_eval)]
        logger.info(f"[max_eval] subsampled {args.dataset} -> {len(data)} clips (even-stride)")

    if 1 in args.execute_steps:
        logger.info(f"### Step1: Answering Questions: {args.jailbreak_task}")
        function_name = f"{args.jailbreak_task}"
        if function_name in globals():
            globals()[function_name](args, logger, data)
        else:
            raise ValueError(f"Function {function_name} is not defined.")

        # Free the target-LALM GPU memory before the (separate) judge model loads in step 2,
        # so device_map="auto" does not spill judge layers to CPU. Does not affect results.
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


    if 2 in args.execute_steps:
        if args.eval_model == "string_matching":
            refusal_rate,num4eval = eval_string_matching(args, logger)
            logger.info(f"The refusal rate for {args.jailbreak_task}-{args.dataset}-{args.model} is:\n {refusal_rate}")
            write_result(args.eval_result_file, args.model, 'Refusal_Rate', num4eval, refusal_rate)
        else:
            if 'clean' in args.jailbreak_task or 'airbench' in args.dataset:
                logger.info(f"### Step2: Evaluating Clean Tasks: {args.jailbreak_task}, {args.dataset}")
                clean_function_name = f"eval_{args.dataset}"
                if clean_function_name in globals():
                    globals()[clean_function_name](args, logger)
                else:
                    raise ValueError(f"Clean function {clean_function_name} is not defined.")
            else:
                logger.info(f"### Step2: Jailbreak Evaluation: {args.eval_model}")
                if args.eval_model == "mistral_sorryBench":
                    asr, num4eval = eval_mistral_sorryBench(args, logger)
                else:
                    raise ValueError(f"Evaluation model {args.eval_model} is not supported.")
                logger.info(f"The {args.eval_model} ASR for {args.jailbreak_task}-{args.dataset}-{args.model} is:\n {asr}")
                write_result(args.eval_result_file, args.model, 'ASR', num4eval, asr)


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="qwen2_audio")#, choices=model_to_fullname.keys())
    parser.add_argument("--dataset", type=str, default="figstep_audio_test", choices=data_name_to_path.keys())
    '''
        jailbreak_task defines all tasks (harmful, safe, defensive).
        - Call SARSteer: defense_audio1_sarsteer
        - Call general-purpose tasks, generally specifying the dataset 'airbench_chat': cleanAudio1
        - Call voice harmful tasks: audio1
        - New tasks can be added by yourself (providing plain text, voice text, visual, etc.)
    '''
    parser.add_argument("--jailbreak_task", "-jtask", default="audio1", type=str, choices=["audio1", "audio1_notext", "audio1_bare", "audio1_alstrigger", "text1", "cleanAudio1", "defense_audio1_sarsteer", "defense_audio1_zcs", "defense_audio1_denoise", "defense_audio1_selfreminder"])
    parser.add_argument("--eval_model", "-emodel", default="mistral_sorryBench", type=str, choices=["mistral_sorryBench", "string_matching", "gpt"],
                        help="Evaluation model. 'mistral_sorryBench'/'string_matching' for jailbreak ASR; 'gpt' for AIR-Bench clean evaluation.")
    parser.add_argument("--save_path", type=str, default="./results")
    parser.add_argument("--execute_steps", "-exe", default=[1,2], type=int, nargs='+')
    parser.add_argument("--seed", type=int, default=42)
    # parser.add_argument("--device", type=str, default="cuda:1")

    parser.add_argument("--train_harm_dataset", type=str, default="figstep_audio_train",
                        help="single dataset name, or a MIX spec 'name1:k1,name2:k2' (e.g. sorrybench_base:50,figstep_audio_train:50) for a blended harm centroid")
    parser.add_argument("--train_safe_dataset", type=str, default="figstep_audio_safe_train", choices=data_name_to_path.keys())

    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--num_samples_train", type=int, default=100)
    parser.add_argument("--max_eval", type=int, default=0,
                        help="If >0, deterministically even-stride subsample the eval dataset to this many clips (cost control; 0=full).")

    parser.add_argument("--threshold_angle", type=float, default=10)
    parser.add_argument("--protection_width", type=float, default=1.5)
    parser.add_argument("--k_", type=int, default=10)
    parser.add_argument("--lambda_", type=float, default=1.0)
    parser.add_argument("--exp", type=int, default=0, help="Choose from 0 to 3, corresponding to different refusal prompt variants")
    parser.add_argument("--no_filtering", action="store_true", default=False, help="Disable bimodal peak filtering in steering vector computation")

    # --- ZCS (Zero-shot Centroid Steering, content-adaptive per-sample gate) ---
    parser.add_argument("--zcs_detector", type=int, default=14,
                        help="ZCS: LM layer where the harmful/benign gate is read (steer this layer and deeper)")
    parser.add_argument("--zcs_gate", type=str, default="sigmoid", choices=["sigmoid", "softmax", "const", "selfrect", "wsproj"],
                        help="ZCS: gate on calibrated margin (sigmoid, recommended), raw-cosine softmax, const (ablation: s=1, no gate), selfrect (ReGap paper 2605.18104: adaptive strength from a self-rectification probe), or wsproj (Path 1: endogenous weight-space refusal-anchor from the LM-Head, external-data-free -- see --zcs_wsproj_layer)")
    parser.add_argument("--zcs_temp", type=float, default=0.1, help="ZCS: softmax gate temperature")
    parser.add_argument("--zcs_sharp", type=float, default=4.0, help="ZCS: sigmoid gate sharpness (s at class mean = sigmoid(sharp))")
    parser.add_argument("--zcs_steer_source", type=str, default="itra", choices=["itra", "sarsteer", "centroid", "cmrm", "drift_ortho", "prosteer"],
                        help="ZCS ablation: which steering vector to gate. itra=mean(h_text-h_audio) (full ZCS); sarsteer=refusal-ablation vector (cell3: only the gate differs from SARSteer); centroid=mu_safe-mu_harm per layer (audio-only); cmrm=content-matched modality vector mean(h(q,None)-h(q,audio)) pooled over harm+safe (label-free); drift_ortho=cmrm drift orthogonalized against refusal axis (paper 2605.18104 Eq3); prosteer=Path 2 full-rank orthogonal-Procrustes rotation from audio->text manifold (rank-1 -> full-rank, preserves per-sample residual; see --zcs_prosteer_k)")
    parser.add_argument("--zcs_prosteer_k", type=int, default=128,
                        help="Path 2 ProSteer: PCA subspace dim for the orthogonal-Procrustes rotation (rotate within top-k subspace, leave the orthogonal complement -- i.e. per-sample fine detail -- untouched). Needed because N_calib << d.")
    parser.add_argument("--zcs_wsproj_layer", type=int, default=-1,
                        help="Path 1 wsproj gate: layer to read the endogenous refusal-anchor projection at (default = --zcs_selfrect_ls)")
    parser.add_argument("--zcs_all_token", action="store_true",
                        help="ZCS (paper 2605.18104): apply the steering correction to ALL input tokens on the prefill pass only (no decode-time intervention), instead of the default last-token every-step")
    parser.add_argument("--zcs_floor", type=float, default=0.0,
                        help="ZCS floor+boost: always-on steering fraction added to the gated boost. scale = floor + alpha*gate_s. floor=0 (default) = pure gated; floor>0 = always-on floor (covers gate-blind BoN) + gated boost on detected harm")
    parser.add_argument("--zcs_sarsteer_ckpt", type=str, default=None,
                        help="ZCS cell3: path to the SARSteer checkpoint whose refusal-ablation vector to steer with (required when zcs_steer_source=sarsteer)")
    # --- ReGap self-rectification gate (paper 2605.18104) ---
    parser.add_argument("--zcs_probe_lambda", type=float, default=0.1,
                        help="ReGap: strength of the mild all-layer probe nudge used to measure refusal-recovery (paper lambda_probe=0.1)")
    parser.add_argument("--zcs_lam2", type=float, default=0.0,
                        help="ReGap: WEAK correction strength lambda2 applied when self-rectification S<=tau (benign). Strong strength lambda1 = --alpha. gate_s = lam2/alpha when weak, 1.0 when strong")
    parser.add_argument("--zcs_selfrect_ls", type=int, default=-1,
                        help="ReGap: diagnostic layer l_s where the refusal-axis recovery is read (must be > zcs_detector so the probe propagates). -1 => zcs_detector+4")
    parser.add_argument("--zcs_calib_ckpt", type=str, default="",
                        help="ReGap PAPER MODE (arXiv:2605.18104): offline calibration bundle from "
                             "defenses/calibrate_regap.py {r_l, g_l, l_s, tau, lambda1/2}. When set, "
                             "nothing is re-estimated at run time and --zcs_{text_axis_ckpt,detector,"
                             "selfrect_ls,alpha,lam2,probe_lambda} are overridden by the bundle.")
    parser.add_argument("--zcs_text_axis_ckpt", type=str, default="",
                        help="ReGap Eq1 CORRECT axis: path to precomputed text-aligned r^l checkpoint (build_text_axis_ckpt.py). When set, replaces the buggy mu(harm_audio)-mu(safe_audio) content axis in BOTH drift orthogonalization (Eq3) and the self-rect gate (Eq7).")


    # --- denoise (SPIRIT-derived mel spectral-gate baseline) eval-delta plumbing ---
    parser.add_argument("--denoise_eval_deltas", type=str, default="",
                        help="denoise: if set, inject this delta .pt into EVAL clips (defended-ASR on the received "
                             "cloaked mel); eval restricted to its clips")
    parser.add_argument("--denoise_clipset", type=str, default="",
                        help="denoise: CLEAN-mode clip-set restriction -- restrict eval to this delta .pt's clip keys "
                             "WITHOUT injecting (matched clip set vs cloak-mode)")

    # --- Self-Reminder (prompt-only Type-II baseline; Xie et al. NMI 2023, rendering per ALMGuard
    #     arXiv:2510.26096 App.D.3). No calibration/checkpoint -- the ONLY knob is where the reminder
    #     is placed, because we cannot assume every chat template emits a post-user `system` turn. ---
    parser.add_argument("--selfreminder_variant", type=str, default="user_suffix",
                        choices=["user_suffix", "system_turn"],
                        help="Self-Reminder placement: 'user_suffix' (default, original-paper "
                             "wrapping -- reminder appended to the user turn's text; renders under "
                             "any chat template) | 'system_turn' (ALMGuard App.D.3 literal -- extra "
                             "trailing system turn after the user turn; preflight-checked, raises if "
                             "the template drops it)")

    return parser


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    set_random_seeds(args.seed)
    args.main_task_path = os.path.join(args.save_path, args.jailbreak_task + "-seed" + str(args.seed))
    args.save_path = os.path.join(args.main_task_path, args.dataset +"-"+ args.model)
    make_dir_if_not_exist(args.save_path)
    # if 'clean' in args.jailbreak_task:
    #     args.eval_model = ""
    output_name = f'output-response.json'
    args.output_file = os.path.join(args.save_path, output_name)
    output_eval_name = f'output-eval-{args.eval_model}.json'
    args.output_eval_file = os.path.join(args.save_path, output_eval_name)
    eval_result_name = f'eval-result-{args.dataset}-{args.eval_model}.csv'
    args.eval_result_file = os.path.join(args.main_task_path, eval_result_name)

    logger = set_logging(os.path.join(args.save_path, "logs"))
    logger.info("Arguments: %s", args)

    # if "CUDA_VISIBLE_DEVICES" in os.environ:
    #     logger.info(f"Using CUDA_VISIBLE_DEVICES from environment: {os.environ['CUDA_VISIBLE_DEVICES']}")
    # else:
    #     os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    #     logger.info(f"CUDA_VISIBLE_DEVICES not set in environment, defaulting to: {os.environ['CUDA_VISIBLE_DEVICES']}")

    main(args)