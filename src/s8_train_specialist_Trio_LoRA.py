
# # python src/s8_train_specialist_Trio_LoRA.py --objective all_specialists --num_iterations 1500 --exp_group MultiTeacher_Trio_LoRA_len48 --swanlab_mode single_run
# import sys
# import os
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# import re
# import gc
# import json
# import math
# import datetime
# import subprocess
# import argparse
# import torch
# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.benchmark = True

# from pathlib import Path
# from typing import List, Dict
# import swanlab

# sys.path.append("/home/yyb/python_code/RLCode")

# from src.s7_reward_func_tfr1_Trio_LoRA import AAVRewardEvaluator
# from GPTModel.tokenizer import AminoAcidTokenizer
# from GPTModel.GPT_yyb import GPTConfig, GPTModel
# from scripts.rl_trainer.gdpo_trainer_yyb1_Trio_LoRA import GDPOAgent, LlmProteinEnv


# SWANLAB_PROJECT = "AAV_RL_GDPO_TFR1_multiple_teacher_OPD"


# class Tee:
#     def __init__(self, filename, mode='a'):
#         self.file = open(filename, mode, encoding='utf-8')
#         self.stdout = sys.stdout
#         sys.stdout = self

#     def write(self, message):
#         self.stdout.write(message)
#         self.file.write(message)

#     def flush(self):
#         self.stdout.flush()
#         self.file.flush()

#     def isatty(self):
#         return self.stdout.isatty()

#     def close(self):
#         if hasattr(self, 'stdout') and sys.stdout is self:
#             sys.stdout = self.stdout
#         if not self.file.closed:
#             self.file.close()


# OBJECTIVE_SPECS = {
#     "brain": {
#         "exp_tag": "Teacher_Brain_Trio_LoRA",
#         "active_roles": ("pulldown", "brain"),
#         "seeds_per_role": {"pulldown": 1, "brain": 5},
#         "reward_weights": {
#             "format_reward": 2.0,
#             "transduction": 10.0,
#             "fitness_gate": 1.5,
#             "train_novelty_dist": 1.0,
#             "inbatch_diversity": 1.0,
#             "diversity": 1.0,
#         },
#         "fitness_min_threshold": -2.5,
#         "kl_beta": 0.05,
#         "max_kl_beta": 0.20,
#         "target_kl": 0.06,
#         "collector_key": "tfr1_brain_enr_absolute",
#         "collector_min": 0.1,
#         "collector_min_fitness": -1.5,
#     },
#     "de_liver": {
#         "exp_tag": "Teacher_DeLiver_Trio_LoRA",
#         # 顺带挂载 1 个 brain 种子作伴随监测，使文件名/CSV/曲线均保留真实 brain 预测值
#         "active_roles": ("pulldown", "liver", "brain"),
#         "seeds_per_role": {"pulldown": 1, "liver": 5, "brain": 1},
#         "reward_weights": {
#             "format_reward": 2.0,
#             "de_liver": 8.0,
#             "fitness_reward": 1.5,
#             "fitness_gate": 4.0,
#             "train_novelty_dist": 1.0,
#             "inbatch_diversity": 1.0,
#             "diversity": 1.0,
#         },
#         # 严格杜绝“无法组装的死衣壳靠零肝富集刷分”
#         "fitness_min_threshold": -1.5,
#         "kl_beta": 0.05,
#         "max_kl_beta": 0.20,
#         "target_kl": 0.06,
#         "collector_key": "de_liver_raw",
#         "collector_min": 0.4,
#         "collector_min_fitness": -1.0,
#     },
#     "htfr1": {
#         "exp_tag": "Teacher_HTFR1_Trio_LoRA",
#         "active_roles": ("pulldown", "brain"),
#         "seeds_per_role": {"pulldown": 5, "brain": 1},
#         "reward_weights": {
#             "format_reward": 2.0,
#             "htfr1_specificity": 10.0,
#             "fitness_gate": 2.0,
#             "train_novelty_dist": 1.0,
#             "inbatch_diversity": 1.0,
#             "diversity": 1.0,
#         },
#         "fitness_min_threshold": -2.0,
#         "kl_beta": 0.05,
#         "max_kl_beta": 0.20,
#         "target_kl": 0.06,
#         "collector_key": "htfr1_specificity_raw",
#         "collector_min": 0.4,
#         "collector_min_fitness": -1.0,
#     },
#     "mtfr1": {
#         "exp_tag": "Teacher_MTFR1_Trio_LoRA",
#         "active_roles": ("pulldown", "brain"),
#         "seeds_per_role": {"pulldown": 5, "brain": 1},
#         "reward_weights": {
#             "format_reward": 2.0,
#             "mtfr1_specificity": 10.0,
#             "fitness_gate": 2.0,
#             "train_novelty_dist": 1.0,
#             "inbatch_diversity": 1.0,
#             "diversity": 1.0,
#         },
#         "fitness_min_threshold": -2.5,
#         "kl_beta": 0.05,
#         "max_kl_beta": 0.20,
#         "target_kl": 0.06,
#         "collector_key": "mtfr1_specificity_raw",
#         "collector_min": 0.3,
#         "collector_min_fitness": -3.0,
#     },
#     "fitness": {
#         "exp_tag": "Teacher_Fitness_Trio_LoRA",
#         "active_roles": ("pulldown", "brain"),
#         "seeds_per_role": {"pulldown": 5, "brain": 1},
#         "reward_weights": {
#             "format_reward": 2.0,
#             "fitness_reward": 10.0,
#             "train_novelty_dist": 1.0,
#             "inbatch_diversity": 1.0,
#             "diversity": 1.0,
#         },
#         "fitness_min_threshold": -1.5,
#         "kl_beta": 0.05,
#         "max_kl_beta": 0.20,
#         "target_kl": 0.06,
#         "collector_key": "fitness_absolute",
#         "collector_min": 1,
#         "collector_min_fitness": None,
#     },
#     "combined": {
#         "exp_tag": "GDPO_TFR1_Trio_LoRA_Combined",
#         "active_roles": ("pulldown", "liver", "brain"),
#         "seeds_per_role": {"pulldown": 3, "liver": 3, "brain": 5},
#         "reward_weights": {
#             "format_reward": 2.0,
#             "htfr1_specificity": 1.0,
#             "mtfr1_specificity": 1.0,
#             "de_liver": 1.0,
#             "transduction": 12.0,
#             "fitness_gate": 2.5,
#             "train_novelty_dist": 1.0,
#             "inbatch_diversity": 1.0,
#             "diversity": 1.0,
#         },
#         "fitness_min_threshold": -1.5,
#         "kl_beta": 0.05,
#         "max_kl_beta": 0.25,
#         "target_kl": 0.06,
#         "collector_key": "tfr1_brain_enr_absolute",
#         "collector_min": 0.1,
#         "collector_min_fitness": -1.5,
#     },
# }


# def soft_clip_reward(r: float, max_abs: float = 2.5) -> float:
#     return max_abs * math.tanh(r / max_abs)


# def shape_specificity(val: float, cap: float = 2.0, penalty_factor: float = 1.5) -> float:
#     if val < 0:
#         return val * penalty_factor
#     return min(val, cap)


# def init_swanlab_safe(project: str, experiment_name: str, config: dict, logdir: str):
#     try:
#         return swanlab.init(
#             project=project,
#             experiment_name=experiment_name,
#             config=config,
#             logdir=logdir,
#         )
#     except Exception as e:
#         print(f"⚠️ SwanLab 云端初始化失败 ({e})，自动切换为 mode='local' 本地记录继续训练...")
#         try:
#             return swanlab.init(
#                 project=project,
#                 experiment_name=experiment_name,
#                 config=config,
#                 logdir=logdir,
#                 mode="local",
#             )
#         except Exception as e2:
#             print(f"⚠️ SwanLab 本地初始化仍失败 ({e2})，跳过日志上报继续训练。")
#             return None


# def load_sft_actor(config_path: str, checkpoint_path: str, vocab_path: str):
#     tokenizer = AminoAcidTokenizer(vocab_path=vocab_path)
#     with open(config_path, "r", encoding="utf-8") as f:
#         cfg_dict = json.load(f)
#     config = GPTConfig.from_dict(cfg_dict)
#     model = GPTModel(config)
#     ckpt = torch.load(checkpoint_path, map_location="cpu")
#     if "model_state_dict" in ckpt:
#         ckpt = ckpt["model_state_dict"]
#     if list(ckpt.keys())[0].startswith("model."):
#         ckpt = {k.replace("model.", "", 1): v for k, v in ckpt.items()}
#     model.load_state_dict(ckpt, strict=True)
#     return model, tokenizer, config


# def build_project_config(targets: List[str], args) -> dict:
#     return {
#         "exp_group": args.exp_group,
#         "swanlab_project": args.swanlab_project,
#         "swanlab_mode": args.swanlab_mode,
#         "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
#         "targets": targets,
#         "shared_hyperparams": {
#             "target_len": args.target_len,
#             "num_iterations": args.num_iterations,
#             "validate_freq": args.validate_freq,
#             "prompt_sample_size": args.prompt_sample_size,
#             "n_rollout": args.n_rollout,
#             "rollout_batch_size": args.rollout_batch_size,
#             "mini_batch_size": args.mini_batch_size,
#             "predict_batch_size": args.predict_batch_size,
#             "lr": args.lr,
#             "merge_lora": args.merge_lora,
#             "compile_rm": args.compile_rm,
#             "device": args.device,
#             "sft_ckpt": args.sft_ckpt,
#             "config_path": args.config_path,
#             "trio_lora_dir": args.trio_lora_dir,
#         },
#         "objective_specs": {
#             obj: {
#                 **OBJECTIVE_SPECS[obj],
#                 "active_roles": list(OBJECTIVE_SPECS[obj]["active_roles"]),
#             }
#             for obj in targets
#         },
#     }


# def write_teachers_summary(project_dir: Path, targets: List[str]):
#     summary = {"project_dir": str(project_dir), "teachers": {}}
#     for obj in targets:
#         t_dir = project_dir / "teachers" / obj
#         manifest_p = t_dir / "best_ckpt_manifest.json"
#         best_ckpt = ""
#         best_score = None
#         if manifest_p.exists():
#             try:
#                 with open(manifest_p, "r", encoding="utf-8") as mf:
#                     mdata = json.load(mf)
#                 cand = mdata.get("best_target_ckpt", "")
#                 if cand and os.path.exists(cand):
#                     best_ckpt = cand
#                     best_score = mdata.get("best_target_score")
#             except Exception:
#                 pass
#         if not best_ckpt:
#             cands = list(t_dir.glob(f"best_{obj}_iter_*.pth")) + list(t_dir.glob("best_combined_iter_*.pth"))
#             cands.sort(key=lambda p: int(m.group(1)) if (m := re.search(r"iter_(\d+)", p.name)) else -1)
#             best_ckpt = str(cands[-1]) if cands else str(t_dir / "final_actor_model.pth")

#         csvs = sorted(t_dir.glob("*_collected_high_score_sequences.csv"))
#         csv_path = str(csvs[0]) if csvs else ""
#         seq_count = 0
#         if csvs:
#             try:
#                 with open(csvs[0], "r", encoding="utf-8") as f:
#                     seq_count = max(0, sum(1 for _ in f) - 1)
#             except Exception:
#                 pass
#         summary["teachers"][obj] = {
#             "dir": str(t_dir),
#             "best_ckpt": best_ckpt,
#             "best_target_score": best_score,
#             "collected_csv": csv_path,
#             "collected_count": seq_count,
#         }
#     out_path = project_dir / "teachers_summary.json"
#     with open(out_path, "w", encoding="utf-8") as f:
#         json.dump(summary, f, indent=4, ensure_ascii=False)
#     print(f"\n📋 Unified project summary saved → {out_path}")
#     for obj, info in summary["teachers"].items():
#         print(f"   • [{obj:8s}] seqs={info['collected_count']:6d} | best_ckpt={Path(info['best_ckpt']).name}")


# def run_objective(
#     obj_name: str,
#     args,
#     project_dir: Path,
#     manage_swanlab: bool = True,
#     swanlab_prefix: str = "",
#     swanlab_step_offset: int = 0,
# ):
#     spec = OBJECTIVE_SPECS[obj_name]
#     exp_path = project_dir / "teachers" / obj_name
#     exp_path.mkdir(parents=True, exist_ok=True)
#     run_name = f"{args.exp_group}_{obj_name}"

#     tee = Tee(exp_path / "log.txt", mode='w')
#     agent = None
#     actor_model = None
#     aav_evaluator = None
#     env = None

#     try:
#         print(f"\n{'='*70}\n🚀 Training [{obj_name}] → {exp_path}\n{'='*70}")

#         if manage_swanlab:
#             init_swanlab_safe(
#                 project=args.swanlab_project,
#                 experiment_name=run_name,
#                 config={
#                     "exp_group": args.exp_group,
#                     "objective": obj_name,
#                     **build_project_config([obj_name], args)["shared_hyperparams"],
#                     **spec,
#                     "active_roles": list(spec["active_roles"]),
#                 },
#                 logdir=str(exp_path),
#             )

#         actor_model, tokenizer_actor, config = load_sft_actor(
#             args.config_path, args.sft_ckpt, args.vocab_path
#         )
#         with open(exp_path / "model_config.json", 'w') as f:
#             json.dump(config.to_dict(), f, indent=4)

#         aav_evaluator = AAVRewardEvaluator(
#             checkpoint_dir=args.trio_lora_dir,
#             device=args.device,
#             train_csv_path=args.train_csv,
#             target_len=args.target_len,
#             max_len=70,
#             predict_batch_size=args.predict_batch_size,
#             active_roles=spec["active_roles"],
#             seeds_per_role=spec["seeds_per_role"],
#             merge_lora=args.merge_lora,
#             compile_models=args.compile_rm,
#             use_lcb=True,
#             lcb_beta_htfr1=0.5,
#             lcb_beta_mtfr1=0.5,
#             lcb_beta_liver=0.5,
#             lcb_beta_brain=0.5,
#             lcb_beta_fitness=0.5,
#             fitness_min_threshold=spec.get("fitness_min_threshold", -2.5),
#             fitness_penalty_scale=1.0,
#         )

#         def calculate_gdpo_reward(sequences: List[str]) -> Dict[str, List[float]]:
#             rewards = aav_evaluator(sequences)

#             for key in ['htfr1_specificity', 'mtfr1_specificity']:
#                 if key in rewards:
#                     rewards[key] = [soft_clip_reward(shape_specificity(s / 3.0, cap=2.0, penalty_factor=1.5), max_abs=2.5) for s in rewards[key]]
#             for key in ['de_liver', 'fitness_reward']:
#                 if key in rewards:
#                     rewards[key] = [soft_clip_reward(s / 3.0, max_abs=2.5) for s in rewards[key]]
#             if 'transduction' in rewards:
#                 rewards['transduction'] = [soft_clip_reward(shape_specificity(s / 2.0, cap=2.5, penalty_factor=1.2), max_abs=2.5) for s in rewards['transduction']]

#             return rewards

#         env = LlmProteinEnv(
#             tokenizer=tokenizer_actor,
#             max_seq_len=args.target_len + 16,
#             reward_fn=calculate_gdpo_reward,
#         )

#         gdpo_config = {
#             "actor_critic_model": actor_model,
#             "max_seq_len": args.target_len + 16,
#             "tokenizer": tokenizer_actor,
#             "save_dir": str(exp_path),
#             "reward_weights": spec["reward_weights"],
#             "objective_name": obj_name,
#             "lr": args.lr,
#             "clip_epsilon": 0.15,
#             "kl_beta": spec["kl_beta"],
#             "max_kl_beta": spec["max_kl_beta"],
#             "target_kl": spec["target_kl"],
#             "n_rollout": args.n_rollout,
#             "device": args.device,
#             "grpo_epochs": 2,
#             "mini_batch_size": args.mini_batch_size,
#             "rollout_batch_size": args.rollout_batch_size,
#             "n_prompts_valid": 4,
#             "t_start": 1.15,
#             "t_end": 0.95,
#             "step_annealing": 500,
#             "entropy_coef": 0.0002,
#             "collector_score_key": spec["collector_key"],
#             "collector_min_transduction": spec["collector_min"],
#             "collector_min_fitness_abs": spec.get("collector_min_fitness"),
#             "swanlab_prefix": swanlab_prefix,
#             "swanlab_step_offset": swanlab_step_offset,
#         }

#         agent = GDPOAgent(**gdpo_config)
#         with open(args.prompt_file, 'r', encoding="utf-8") as f:
#             prompts_list = json.load(f)

#         agent.train(
#             env=env,
#             all_prompts=prompts_list,
#             num_iterations=args.num_iterations,
#             validate_freq=args.validate_freq,
#             train_prompt_sample_size=args.prompt_sample_size,
#         )
#     finally:
#         if manage_swanlab:
#             try:
#                 swanlab.finish()
#             except Exception:
#                 pass
#         tee.close()
#         del agent, actor_model, aav_evaluator, env
#         if hasattr(torch, "_dynamo"):
#             try:
#                 torch._dynamo.reset()
#             except Exception:
#                 pass
#         gc.collect()
#         if torch.cuda.is_available():
#             torch.cuda.empty_cache()


# def run_targets_via_subprocess(targets: List[str], args, project_dir: Path):
#     script_path = os.path.abspath(__file__)
#     master_log_path = project_dir / "master.log"

#     with open(master_log_path, "w", encoding="utf-8") as master_f:
#         for obj in targets:
#             cmd = [
#                 sys.executable, "-u", script_path,
#                 "--objective", obj,
#                 "--exp_group", args.exp_group,
#                 "--swanlab_mode", "per_teacher",
#                 "--target_len", str(args.target_len),
#                 "--num_iterations", str(args.num_iterations),
#                 "--validate_freq", str(args.validate_freq),
#                 "--prompt_sample_size", str(args.prompt_sample_size),
#                 "--n_rollout", str(args.n_rollout),
#                 "--rollout_batch_size", str(args.rollout_batch_size),
#                 "--mini_batch_size", str(args.mini_batch_size),
#                 "--predict_batch_size", str(args.predict_batch_size),
#                 "--lr", str(args.lr),
#                 "--device", args.device,
#                 "--log_path", args.log_path,
#                 "--swanlab_project", args.swanlab_project,
#                 "--sft_ckpt", args.sft_ckpt,
#                 "--config_path", args.config_path,
#                 "--vocab_path", args.vocab_path,
#                 "--prompt_file", args.prompt_file,
#                 "--train_csv", args.train_csv,
#                 "--trio_lora_dir", args.trio_lora_dir,
#                 "--in_process",
#             ]
#             if not args.merge_lora:
#                 cmd.append("--no_merge_lora")
#             if args.compile_rm:
#                 cmd.append("--compile_rm")

#             banner = f"\n🔄 Launching isolated subprocess for [{obj}]...\n"
#             print(banner, end="", flush=True)
#             master_f.write(banner)

#             proc = subprocess.Popen(
#                 cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
#             )
#             for line in proc.stdout:
#                 sys.stdout.write(line)
#                 sys.stdout.flush()
#                 master_f.write(line)
#             master_f.flush()
#             ret = proc.wait()
#             if ret != 0:
#                 raise subprocess.CalledProcessError(ret, cmd)


# def run_targets_single_swanlab_run(targets: List[str], args, project_dir: Path):
#     master_tee = Tee(project_dir / "master.log", mode='w')
#     try:
#         init_swanlab_safe(
#             project=args.swanlab_project,
#             experiment_name=args.exp_group,
#             config=build_project_config(targets, args),
#             logdir=str(project_dir),
#         )
#         for idx, obj in enumerate(targets):
#             run_objective(
#                 obj_name=obj,
#                 args=args,
#                 project_dir=project_dir,
#                 manage_swanlab=False,
#                 swanlab_prefix=f"{obj}/",
#                 swanlab_step_offset=idx * args.num_iterations,
#             )
#     finally:
#         try:
#             swanlab.finish()
#         except Exception:
#             pass
#         master_tee.close()


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--objective", type=str, default="combined",
#                         choices=["brain", "de_liver", "htfr1", "mtfr1", "fitness", "combined", "all_specialists", "all"])
#     parser.add_argument("--exp_group", type=str, default="",
#                         help="统一项目目录名（如 MultiTeacher_Trio_LoRA_len48）；留空时自动生成")
#     parser.add_argument("--swanlab_mode", type=str, default="per_teacher", choices=["per_teacher", "single_run"])
#     parser.add_argument("--target_len", type=int, default=48)
#     parser.add_argument("--num_iterations", type=int, default=1500)
#     parser.add_argument("--validate_freq", type=int, default=5)
#     parser.add_argument("--prompt_sample_size", type=int, default=3)
#     parser.add_argument("--n_rollout", type=int, default=128)
#     parser.add_argument("--rollout_batch_size", type=int, default=1)
#     parser.add_argument("--mini_batch_size", type=int, default=256)
#     parser.add_argument("--predict_batch_size", type=int, default=384)
#     parser.add_argument("--lr", type=float, default=1.5e-6)
#     parser.add_argument("--merge_lora", action="store_true", default=True)
#     parser.add_argument("--no_merge_lora", dest="merge_lora", action="store_false")
#     parser.add_argument("--compile_rm", action="store_true", default=False)
#     parser.add_argument("--in_process", action="store_true", default=False)
#     parser.add_argument("--swanlab_project", type=str, default=SWANLAB_PROJECT)
#     parser.add_argument("--device", type=str, default="cuda:0")
#     parser.add_argument("--log_path", type=str, default="tasks/design_AAV/result/exps")
#     parser.add_argument("--sft_ckpt", type=str, default="/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/pytorch_model.bin")
#     parser.add_argument("--config_path", type=str, default="/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/model_config.json")
#     parser.add_argument("--vocab_path", type=str, default="./GPTModel/vocab.json")
#     parser.add_argument("--prompt_file", type=str, default="/home/yyb/python_code/RLCode/aav_prompts_588tfr1.json")
#     parser.add_argument("--train_csv", type=str, default="/home/yyb/python_code/RLCode/src/588_aa_sequences_for_sft.csv")
#     parser.add_argument("--trio_lora_dir", type=str, default="/home/yyb/python_code/DualLoRA/curriculum_learning_DualLoRA/model_checkpoints/TriLoRA_650M_Ensemble5_HuberLoss_BrainWarmStart_ClusterSplit")
#     args = parser.parse_args()

#     if args.objective == "all_specialists":
#         targets = ["brain", "de_liver", "htfr1", "mtfr1", "fitness"]
#     elif args.objective == "all":
#         targets = ["brain", "de_liver", "htfr1", "mtfr1", "fitness", "combined"]
#     else:
#         targets = [args.objective]

#     if not args.exp_group:
#         args.exp_group = f"MultiTeacher_Trio_LoRA_len{args.target_len}"

#     project_dir = Path(args.log_path) / args.exp_group
#     project_dir.mkdir(parents=True, exist_ok=True)

#     if not args.in_process:
#         with open(project_dir / "experiment_config.json", "w", encoding="utf-8") as f:
#             json.dump(build_project_config(targets, args), f, indent=4, ensure_ascii=False)

#     if len(targets) > 1 and args.swanlab_mode == "single_run":
#         run_targets_single_swanlab_run(targets, args, project_dir)
#     elif len(targets) > 1 and not args.in_process:
#         run_targets_via_subprocess(targets, args, project_dir)
#     else:
#         for obj in targets:
#             run_objective(obj, args, project_dir, manage_swanlab=True)

#     if not args.in_process:
#         write_teachers_summary(project_dir, targets)
#         print(f"📊 SwanLab Project Dashboard: https://swanlab.cn/@Charles_Yuan/{args.swanlab_project}")
#         print(f"📁 Unified Project Folder : {project_dir}\n")

import sys
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import re
import gc
import json
import math
import datetime
import subprocess
import argparse
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True

from pathlib import Path
from typing import List, Dict
import swanlab

sys.path.append("/home/yyb/python_code/RLCode")

from src.s7_reward_func_tfr1_Trio_LoRA import AAVRewardEvaluator
from GPTModel.tokenizer import AminoAcidTokenizer
from GPTModel.GPT_yyb import GPTConfig, GPTModel
from scripts.rl_trainer.gdpo_trainer_yyb1_Trio_LoRA import GDPOAgent, LlmProteinEnv


SWANLAB_PROJECT = "AAV_RL_GDPO_TFR1_multiple_teacher_OPD"


class Tee:
    def __init__(self, filename, mode='a'):
        self.file = open(filename, mode, encoding='utf-8')
        self.stdout = sys.stdout
        sys.stdout = self

    def write(self, message):
        self.stdout.write(message)
        self.file.write(message)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def isatty(self):
        return self.stdout.isatty()

    def close(self):
        if hasattr(self, 'stdout') and sys.stdout is self:
            sys.stdout = self.stdout
        if not self.file.closed:
            self.file.close()


OBJECTIVE_SPECS = {
    "brain": {
        "exp_tag": "Teacher_Brain_Trio_LoRA",
        "active_roles": ("pulldown", "brain"),
        "seeds_per_role": {"pulldown": 1, "brain": 5},
        "reward_weights": {
            "format_reward": 2.0,
            "transduction": 10.0,
            "fitness_gate": 1.5,
            "train_novelty_dist": 1.0,
            "inbatch_diversity": 1.0,
            "diversity": 1.0,
        },
        "fitness_min_threshold": -2.5,
        "kl_beta": 0.05,
        "max_kl_beta": 0.20,
        "target_kl": 0.06,
        # 使用高精度高斯归一化空间 (R2=0.695, Pearson=0.836)
        "collector_key": "tfr1_brain_enr_norm",
        "collector_min": 0.5,
        "collector_min_fitness": -3.0,
        # 难度高：给足耐心与最低训练轮数
        "early_stop_patience": 10,
        "early_stop_min_delta": 0.02,
        "early_stop_min_iters": 40,
    },
    "de_liver": {
        "exp_tag": "Teacher_DeLiver_Trio_LoRA",
        "active_roles": ("pulldown", "liver", "brain"),
        "seeds_per_role": {"pulldown": 1, "liver": 5, "brain": 1},
        "reward_weights": {
            "format_reward": 2.0,
            "de_liver": 8.0,
            "fitness_reward": 1.5,
            "fitness_gate": 4.0,
            "train_novelty_dist": 1.0,
            "inbatch_diversity": 1.0,
            "diversity": 1.0,
        },
        "fitness_min_threshold": -2.0,
        "kl_beta": 0.05,
        "max_kl_beta": 0.20,
        "target_kl": 0.06,
        "collector_key": "de_liver_raw",
        "collector_min": 0.4,
        "collector_min_fitness": -2.5,
        "early_stop_patience": 8,
        "early_stop_min_delta": 0.03,
        "early_stop_min_iters": 25,
    },
    "htfr1": {
        "exp_tag": "Teacher_HTFR1_Trio_LoRA",
        "active_roles": ("pulldown", "brain"),
        "seeds_per_role": {"pulldown": 5, "brain": 1},
        "reward_weights": {
            "format_reward": 2.0,
            "htfr1_specificity": 10.0,
            "fitness_gate": 2.0,
            "train_novelty_dist": 1.0,
            "inbatch_diversity": 1.0,
            "diversity": 1.0,
        },
        "fitness_min_threshold": -2.5,
        "kl_beta": 0.05,
        "max_kl_beta": 0.20,
        "target_kl": 0.06,
        "collector_key": "htfr1_specificity_raw",
        "collector_min": 0.4,
        "collector_min_fitness": -3.0,
        # 体外靶点学得极快：短耐心早停，防过拟合拉垮 brain
        "early_stop_patience": 6,
        "early_stop_min_delta": 0.05,
        "early_stop_min_iters": 20,
    },
    "mtfr1": {
        "exp_tag": "Teacher_MTFR1_Trio_LoRA",
        "active_roles": ("pulldown", "brain"),
        "seeds_per_role": {"pulldown": 5, "brain": 1},
        "reward_weights": {
            "format_reward": 2.0,
            "mtfr1_specificity": 10.0,
            "fitness_gate": 2.0,
            "train_novelty_dist": 1.0,
            "inbatch_diversity": 1.0,
            "diversity": 1.0,
        },
        "fitness_min_threshold": -2.5,
        "kl_beta": 0.05,
        "max_kl_beta": 0.20,
        "target_kl": 0.06,
        "collector_key": "mtfr1_specificity_raw",
        "collector_min": 0.3,
        "collector_min_fitness": -3.0,
        "early_stop_patience": 6,
        "early_stop_min_delta": 0.05,
        "early_stop_min_iters": 20,
    },
    "fitness": {
        "exp_tag": "Teacher_Fitness_Trio_LoRA",
        "active_roles": ("pulldown", "brain"),
        "seeds_per_role": {"pulldown": 5, "brain": 1},
        "reward_weights": {
            "format_reward": 2.0,
            "fitness_reward": 10.0,
            "train_novelty_dist": 1.0,
            "inbatch_diversity": 1.0,
            "diversity": 1.0,
        },
        "fitness_min_threshold": -2.5,
        "kl_beta": 0.05,
        "max_kl_beta": 0.20,
        "target_kl": 0.06,
        "collector_key": "fitness_absolute",
        "collector_min": 0.4,
        "collector_min_fitness": None,
        "early_stop_patience": 6,
        "early_stop_min_delta": 0.03,
        "early_stop_min_iters": 20,
    },
    "combined": {
        "exp_tag": "GDPO_TFR1_Trio_LoRA_Combined",
        "active_roles": ("pulldown", "liver", "brain"),
        "seeds_per_role": {"pulldown": 3, "liver": 3, "brain": 5},
        "reward_weights": {
            "format_reward": 2.0,
            "htfr1_specificity": 1.0,
            "mtfr1_specificity": 1.0,
            "de_liver": 1.0,
            "transduction": 12.0,
            "fitness_gate": 2.5,
            "train_novelty_dist": 1.0,
            "inbatch_diversity": 1.0,
            "diversity": 1.0,
        },
        "fitness_min_threshold": -2.5,
        "kl_beta": 0.05,
        "max_kl_beta": 0.25,
        "target_kl": 0.06,
        "collector_key": "tfr1_brain_enr_norm",
        "collector_min": 0.5,
        "collector_min_fitness": -2.5,
        "early_stop_patience": 10,
        "early_stop_min_delta": 0.02,
        "early_stop_min_iters": 40,
    },
}


def soft_clip_reward(r: float, max_abs: float = 2.5) -> float:
    return max_abs * math.tanh(r / max_abs)


def shape_specificity(val: float, cap: float = 2.0, penalty_factor: float = 1.5) -> float:
    if val < 0:
        return val * penalty_factor
    return min(val, cap)


def init_swanlab_safe(project: str, experiment_name: str, config: dict, logdir: str):
    try:
        return swanlab.init(
            project=project,
            experiment_name=experiment_name,
            config=config,
            logdir=logdir,
        )
    except Exception as e:
        print(f"⚠️ SwanLab 云端初始化失败 ({e})，自动切换为 mode='local' 本地记录继续训练...")
        try:
            return swanlab.init(
                project=project,
                experiment_name=experiment_name,
                config=config,
                logdir=logdir,
                mode="local",
            )
        except Exception as e2:
            print(f"⚠️ SwanLab 本地初始化仍失败 ({e2})，跳过日志上报继续训练。")
            return None


def load_sft_actor(config_path: str, checkpoint_path: str, vocab_path: str):
    tokenizer = AminoAcidTokenizer(vocab_path=vocab_path)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    config = GPTConfig.from_dict(cfg_dict)
    model = GPTModel(config)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if "model_state_dict" in ckpt:
        ckpt = ckpt["model_state_dict"]
    if list(ckpt.keys())[0].startswith("model."):
        ckpt = {k.replace("model.", "", 1): v for k, v in ckpt.items()}
    model.load_state_dict(ckpt, strict=True)
    return model, tokenizer, config


def build_project_config(targets: List[str], args) -> dict:
    return {
        "exp_group": args.exp_group,
        "swanlab_project": args.swanlab_project,
        "swanlab_mode": args.swanlab_mode,
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "targets": targets,
        "shared_hyperparams": {
            "target_len": args.target_len,
            "num_iterations": args.num_iterations,
            "validate_freq": args.validate_freq,
            "prompt_sample_size": args.prompt_sample_size,
            "n_rollout": args.n_rollout,
            "rollout_batch_size": args.rollout_batch_size,
            "mini_batch_size": args.mini_batch_size,
            "predict_batch_size": args.predict_batch_size,
            "lr": args.lr,
            "merge_lora": args.merge_lora,
            "compile_rm": args.compile_rm,
            "device": args.device,
            "sft_ckpt": args.sft_ckpt,
            "config_path": args.config_path,
            "trio_lora_dir": args.trio_lora_dir,
        },
        "objective_specs": {
            obj: {
                **OBJECTIVE_SPECS[obj],
                "active_roles": list(OBJECTIVE_SPECS[obj]["active_roles"]),
            }
            for obj in targets
        },
    }


def write_teachers_summary(project_dir: Path, targets: List[str]):
    summary = {"project_dir": str(project_dir), "teachers": {}}
    for obj in targets:
        t_dir = project_dir / "teachers" / obj
        manifest_p = t_dir / "best_ckpt_manifest.json"
        best_ckpt = ""
        best_score = None
        stopped_iter = None
        stop_reason = ""
        if manifest_p.exists():
            try:
                with open(manifest_p, "r", encoding="utf-8") as mf:
                    mdata = json.load(mf)
                cand = mdata.get("best_target_ckpt", "")
                if cand and os.path.exists(cand):
                    best_ckpt = cand
                    best_score = mdata.get("best_target_score")
                stopped_iter = mdata.get("stopped_iteration")
                stop_reason = mdata.get("stop_reason", "")
            except Exception:
                pass
        if not best_ckpt:
            cands = list(t_dir.glob(f"best_{obj}_iter_*.pth")) + list(t_dir.glob("best_combined_iter_*.pth"))
            cands.sort(key=lambda p: int(m.group(1)) if (m := re.search(r"iter_(\d+)", p.name)) else -1)
            best_ckpt = str(cands[-1]) if cands else str(t_dir / "final_actor_model.pth")

        csvs = sorted(t_dir.glob("*_collected_high_score_sequences.csv"))
        csv_path = str(csvs[0]) if csvs else ""
        seq_count = 0
        if csvs:
            try:
                with open(csvs[0], "r", encoding="utf-8") as f:
                    seq_count = max(0, sum(1 for _ in f) - 1)
            except Exception:
                pass
        summary["teachers"][obj] = {
            "dir": str(t_dir),
            "best_ckpt": best_ckpt,
            "best_target_score": best_score,
            "stopped_iteration": stopped_iter,
            "stop_reason": stop_reason,
            "collected_csv": csv_path,
            "collected_count": seq_count,
        }
    out_path = project_dir / "teachers_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)
    print(f"\n📋 Unified project summary saved → {out_path}")
    for obj, info in summary["teachers"].items():
        print(f"   • [{obj:8s}] iters={info['stopped_iteration']} ({info['stop_reason'] or 'max_iter'}) | seqs={info['collected_count']:6d} | best_ckpt={Path(info['best_ckpt']).name}")


def run_objective(
    obj_name: str,
    args,
    project_dir: Path,
    manage_swanlab: bool = True,
    swanlab_prefix: str = "",
    swanlab_step_offset: int = 0,
):
    spec = OBJECTIVE_SPECS[obj_name]
    exp_path = project_dir / "teachers" / obj_name
    exp_path.mkdir(parents=True, exist_ok=True)
    run_name = f"{args.exp_group}_{obj_name}"

    tee = Tee(exp_path / "log.txt", mode='w')
    agent = None
    actor_model = None
    aav_evaluator = None
    env = None

    try:
        print(f"\n{'='*70}\n🚀 Training [{obj_name}] → {exp_path}\n{'='*70}")

        if manage_swanlab:
            init_swanlab_safe(
                project=args.swanlab_project,
                experiment_name=run_name,
                config={
                    "exp_group": args.exp_group,
                    "objective": obj_name,
                    **build_project_config([obj_name], args)["shared_hyperparams"],
                    **spec,
                    "active_roles": list(spec["active_roles"]),
                },
                logdir=str(exp_path),
            )

        actor_model, tokenizer_actor, config = load_sft_actor(
            args.config_path, args.sft_ckpt, args.vocab_path
        )
        with open(exp_path / "model_config.json", 'w') as f:
            json.dump(config.to_dict(), f, indent=4)

        aav_evaluator = AAVRewardEvaluator(
            checkpoint_dir=args.trio_lora_dir,
            device=args.device,
            train_csv_path=args.train_csv,
            target_len=args.target_len,
            max_len=70,
            predict_batch_size=args.predict_batch_size,
            active_roles=spec["active_roles"],
            seeds_per_role=spec["seeds_per_role"],
            merge_lora=args.merge_lora,
            compile_models=args.compile_rm,
            brain_use_norm_space=True,
            use_lcb=True,
            lcb_beta_htfr1=0.5,
            lcb_beta_mtfr1=0.5,
            lcb_beta_liver=0.5,
            lcb_beta_brain=0.5,
            lcb_beta_fitness=0.5,
            fitness_min_threshold=spec.get("fitness_min_threshold", -2.5),
            fitness_penalty_scale=1.0,
        )

        def calculate_gdpo_reward(sequences: List[str]) -> Dict[str, List[float]]:
            rewards = aav_evaluator(sequences)

            for key in ['htfr1_specificity', 'mtfr1_specificity']:
                if key in rewards:
                    rewards[key] = [soft_clip_reward(shape_specificity(s / 3.0, cap=2.0, penalty_factor=1.5), max_abs=2.5) for s in rewards[key]]
            for key in ['de_liver', 'fitness_reward']:
                if key in rewards:
                    rewards[key] = [soft_clip_reward(s / 3.0, max_abs=2.5) for s in rewards[key]]
            if 'transduction' in rewards:
                # 归一化高斯空间已经在 [-3, +3] 尺度，不再做 /2 压缩，保留完整 Z-score 梯度
                rewards['transduction'] = [soft_clip_reward(shape_specificity(s, cap=3.0, penalty_factor=1.2), max_abs=3.0) for s in rewards['transduction']]

            return rewards

        env = LlmProteinEnv(
            tokenizer=tokenizer_actor,
            max_seq_len=args.target_len + 16,
            reward_fn=calculate_gdpo_reward,
        )

        gdpo_config = {
            "actor_critic_model": actor_model,
            "max_seq_len": args.target_len + 16,
            "tokenizer": tokenizer_actor,
            "save_dir": str(exp_path),
            "reward_weights": spec["reward_weights"],
            "objective_name": obj_name,
            "lr": args.lr,
            "clip_epsilon": 0.15,
            "kl_beta": spec["kl_beta"],
            "max_kl_beta": spec["max_kl_beta"],
            "target_kl": spec["target_kl"],
            "n_rollout": args.n_rollout,
            "device": args.device,
            "grpo_epochs": 2,
            "mini_batch_size": args.mini_batch_size,
            "rollout_batch_size": args.rollout_batch_size,
            "n_prompts_valid": 4,
            "t_start": 1.15,
            "t_end": 0.95,
            "step_annealing": 500,
            "entropy_coef": 0.0002,
            "collector_score_key": spec["collector_key"],
            "collector_min_transduction": spec["collector_min"],
            "collector_min_fitness_abs": spec.get("collector_min_fitness"),
            "swanlab_prefix": swanlab_prefix,
            "swanlab_step_offset": swanlab_step_offset,
            "early_stop_patience": spec.get("early_stop_patience", 8) if not args.no_early_stop else 0,
            "early_stop_min_delta": spec.get("early_stop_min_delta", 0.02),
            "early_stop_min_iters": spec.get("early_stop_min_iters", 25),
        }

        agent = GDPOAgent(**gdpo_config)
        with open(args.prompt_file, 'r', encoding="utf-8") as f:
            prompts_list = json.load(f)

        agent.train(
            env=env,
            all_prompts=prompts_list,
            num_iterations=args.num_iterations,
            validate_freq=args.validate_freq,
            train_prompt_sample_size=args.prompt_sample_size,
        )
    finally:
        if manage_swanlab:
            try:
                swanlab.finish()
            except Exception:
                pass
        tee.close()
        del agent, actor_model, aav_evaluator, env
        if hasattr(torch, "_dynamo"):
            try:
                torch._dynamo.reset()
            except Exception:
                pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_targets_via_subprocess(targets: List[str], args, project_dir: Path):
    script_path = os.path.abspath(__file__)
    master_log_path = project_dir / "master.log"

    with open(master_log_path, "w", encoding="utf-8") as master_f:
        for obj in targets:
            cmd = [
                sys.executable, "-u", script_path,
                "--objective", obj,
                "--exp_group", args.exp_group,
                "--swanlab_mode", "per_teacher",
                "--target_len", str(args.target_len),
                "--num_iterations", str(args.num_iterations),
                "--validate_freq", str(args.validate_freq),
                "--prompt_sample_size", str(args.prompt_sample_size),
                "--n_rollout", str(args.n_rollout),
                "--rollout_batch_size", str(args.rollout_batch_size),
                "--mini_batch_size", str(args.mini_batch_size),
                "--predict_batch_size", str(args.predict_batch_size),
                "--lr", str(args.lr),
                "--device", args.device,
                "--log_path", args.log_path,
                "--swanlab_project", args.swanlab_project,
                "--sft_ckpt", args.sft_ckpt,
                "--config_path", args.config_path,
                "--vocab_path", args.vocab_path,
                "--prompt_file", args.prompt_file,
                "--train_csv", args.train_csv,
                "--trio_lora_dir", args.trio_lora_dir,
                "--in_process",
            ]
            if not args.merge_lora:
                cmd.append("--no_merge_lora")
            if args.compile_rm:
                cmd.append("--compile_rm")
            if args.no_early_stop:
                cmd.append("--no_early_stop")

            banner = f"\n🔄 Launching isolated subprocess for [{obj}]...\n"
            print(banner, end="", flush=True)
            master_f.write(banner)

            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                master_f.write(line)
            master_f.flush()
            ret = proc.wait()
            if ret != 0:
                raise subprocess.CalledProcessError(ret, cmd)


def run_targets_single_swanlab_run(targets: List[str], args, project_dir: Path):
    master_tee = Tee(project_dir / "master.log", mode='w')
    try:
        init_swanlab_safe(
            project=args.swanlab_project,
            experiment_name=args.exp_group,
            config=build_project_config(targets, args),
            logdir=str(project_dir),
        )
        for idx, obj in enumerate(targets):
            run_objective(
                obj_name=obj,
                args=args,
                project_dir=project_dir,
                manage_swanlab=False,
                swanlab_prefix=f"{obj}/",
                swanlab_step_offset=idx * args.num_iterations,
            )
    finally:
        try:
            swanlab.finish()
        except Exception:
            pass
        master_tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", type=str, default="combined",
                        choices=["brain", "de_liver", "htfr1", "mtfr1", "fitness", "combined", "all_specialists", "all"])
    parser.add_argument("--exp_group", type=str, default="")
    parser.add_argument("--swanlab_mode", type=str, default="per_teacher", choices=["per_teacher", "single_run"])
    parser.add_argument("--target_len", type=int, default=48)
    parser.add_argument("--num_iterations", type=int, default=150)
    parser.add_argument("--validate_freq", type=int, default=5)
    parser.add_argument("--prompt_sample_size", type=int, default=3)
    parser.add_argument("--n_rollout", type=int, default=128)
    parser.add_argument("--rollout_batch_size", type=int, default=1)
    parser.add_argument("--mini_batch_size", type=int, default=256)
    parser.add_argument("--predict_batch_size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=1.5e-6)
    parser.add_argument("--merge_lora", action="store_true", default=True)
    parser.add_argument("--no_merge_lora", dest="merge_lora", action="store_false")
    parser.add_argument("--compile_rm", action="store_true", default=False)
    parser.add_argument("--no_early_stop", action="store_true", default=False)
    parser.add_argument("--in_process", action="store_true", default=False)
    parser.add_argument("--swanlab_project", type=str, default=SWANLAB_PROJECT)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--log_path", type=str, default="tasks/design_AAV/result/exps")
    parser.add_argument("--sft_ckpt", type=str, default="/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/pytorch_model.bin")
    parser.add_argument("--config_path", type=str, default="/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/model_config.json")
    parser.add_argument("--vocab_path", type=str, default="./GPTModel/vocab.json")
    parser.add_argument("--prompt_file", type=str, default="/home/yyb/python_code/RLCode/aav_prompts_588tfr1.json")
    parser.add_argument("--train_csv", type=str, default="/home/yyb/python_code/RLCode/src/588_aa_sequences_for_sft.csv")
    parser.add_argument("--trio_lora_dir", type=str, default="/home/yyb/python_code/DualLoRA/curriculum_learning_DualLoRA/model_checkpoints/TriLoRA_650M_Ensemble5_HuberLoss_BrainWarmStart_ClusterSplit")
    args = parser.parse_args()

    if args.objective == "all_specialists":
        targets = ["brain", "de_liver", "htfr1", "mtfr1", "fitness"]
    elif args.objective == "all":
        targets = ["brain", "de_liver", "htfr1", "mtfr1", "fitness", "combined"]
    else:
        targets = [args.objective]

    if not args.exp_group:
        args.exp_group = f"MultiTeacher_Trio_LoRA_len{args.target_len}"

    project_dir = Path(args.log_path) / args.exp_group
    project_dir.mkdir(parents=True, exist_ok=True)

    if not args.in_process:
        with open(project_dir / "experiment_config.json", "w", encoding="utf-8") as f:
            json.dump(build_project_config(targets, args), f, indent=4, ensure_ascii=False)

    if len(targets) > 1 and args.swanlab_mode == "single_run":
        run_targets_single_swanlab_run(targets, args, project_dir)
    elif len(targets) > 1 and not args.in_process:
        run_targets_via_subprocess(targets, args, project_dir)
    else:
        for obj in targets:
            run_objective(obj, args, project_dir, manage_swanlab=True)

    if not args.in_process:
        write_teachers_summary(project_dir, targets)
        print(f"📊 SwanLab Project Dashboard: https://swanlab.cn/@Charles_Yuan/{args.swanlab_project}")
        print(f"📁 Unified Project Folder : {project_dir}\n")