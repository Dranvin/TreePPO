"""Train the full TreePPO method on one CUDA node."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
paths = [ROOT, ROOT / "third_party", ROOT / "environment/search/search_r1_patches"]
sys.path[:0] = list(map(str, paths))
os.environ["PYTHONPATH"] = os.pathsep.join(
    sys.path[:3] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
)
os.environ.setdefault("VLLM_USE_V1", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "XFORMERS")


def configure(args):
    cfg = json.loads((ROOT / "config.json").read_text())
    d, t, model, critic = (
        cfg["data"],
        cfg["trainer"],
        cfg["actor_rollout_ref"],
        cfg["turn_critic"],
    )
    m, a, r = t["mcts_branching"], model["actor"], model["rollout"]
    task = args.task
    cfg["task"] = task
    folder = ROOT / "data" / task
    run = (
        args.output or ROOT / "outputs" / f"{task}-{args.size}-s{args.seed}"
    ).resolve()
    actor = (
        str(args.actor.resolve())
        if args.actor
        else f"Qwen/Qwen2.5-{args.size}-Instruct"
    )
    model["model"]["path"] = actor
    cfg["critic"]["model"].update(path=actor, tokenizer_path=actor)
    cfg["reward_model"]["model"].update(input_tokenizer=actor)
    critic["model_path"] = str(args.critic.resolve()) if args.critic else actor
    d.update(
        train_files=str((args.train or folder / "train.parquet").resolve()),
        val_files=str(
            (
                args.val
                or folder
                / ("valid_seen.parquet" if task == "alfworld" else "val.parquet")
            ).resolve()
        ),
        seed=args.seed,
    )
    t.update(
        default_local_dir=str(run), experiment_name=run.name, n_gpus_per_node=args.gpus
    )
    if args.wandb:
        t["logger"].append("wandb")
    m.update(
        disk_root=str(run / "mcts_state/live/trees"),
        embed_cache_path=str(run / "mcts_state/live/embed_cache.npz"),
    )
    if args.encoder:
        m["encoder_model_path"] = str(args.encoder.resolve())
    if task == "search":
        if args.url:
            cfg["retriever"]["url"] = args.url
    else:
        alf = task == "alfworld"
        if args.url:
            cfg[task + "_env_url"] = args.url
        steps = 150 if alf else 120
        length = 24576 if alf else 28672
        cfg["max_turns"] = 40 if alf else 15
        d.update(
            max_start_length=2048 if alf else 4096,
            max_prompt_length=length,
            max_response_length=length,
            max_obs_length=2048 if alf else 4096,
            train_batch_size=32,
            val_batch_size=32,
        )
        t.update(
            critic_warmup=31,
            warmup_extra_rollouts=4,
            invalid_action_stop_count=0,
            force_answer_on_max_turns=False,
            actor_update_max_response_length=length,
            test_freq=5,
            save_freq=steps,
            checkpoint_steps=[steps],
            total_training_steps=steps + 1,
            stage1_training_steps=steps + 1,
        )
        t["branching"]["initial_rollouts_per_question"] = 4
        m["match_mode"] = "normalized"
        critic.update(lr=2e-6, total_training_steps=steps + 1, micro_batch_size=4)
        a.update(
            kl_loss_coef=0.01,
            entropy_coeff=0.0,
            ppo_mini_batch_size=32,
            ppo_micro_batch_size=8,
            ppo_max_token_len_per_gpu=32768,
        )
        cfg["algorithm"]["kl_ctrl"]["kl_coef"] = 0.01
        r.update(
            n_agent=4,
            warmup_n_agent=4,
            prompt_length=length,
            response_length=512,
            max_num_batched_tokens=32768,
            log_prob_micro_batch_size=8,
            log_prob_max_token_len_per_gpu=32768,
            temperature=1.0,
            top_p=1.0,
        )
        model["ref"].update(
            log_prob_micro_batch_size=8, log_prob_max_token_len_per_gpu=32768
        )
    if not (
        m["enabled"]
        and t["branching"]["enabled"]
        and m["return_stats_scope"] == "history"
        and m["critic_target_source"] == "blended"
        and m["critic_target_current_weight"] == 0.8
        and m["selection_mode"] == "question_medium_two_rounds_root"
        and a["policy_loss_mode"] == "turn_atpo"
    ):
        raise ValueError("Full TreePPO configuration required")
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["search", "alfworld", "webshop"])
    parser.add_argument("--size", choices=["3B", "7B"], default="3B")
    for opt in ["train", "val", "output", "actor", "critic", "encoder"]:
        parser.add_argument("--" + opt, type=Path)
    parser.add_argument("--gpus", type=int, choices=[1, 2, 4, 8], default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--url", help="Full retrieval endpoint or interactive server base URL"
    )
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print resolved configuration only"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate input files and training imports on a CPU",
    )
    args = parser.parse_args()
    cfg = configure(args)
    if args.dry_run:
        print(json.dumps(cfg, indent=2))
        return
    import pyarrow.parquet as pq

    for k in ["train_files", "val_files"]:
        f = pq.ParquetFile(cfg["data"][k])
        missing = {
            "prompt",
            "question",
            "reward_model",
            "extra_info",
            "data_source",
        } - set(f.schema_arrow.names)
        minimum = cfg["data"]["train_batch_size"] if k == "train_files" else 1
        if missing or f.metadata.num_rows < minimum:
            raise ValueError(f"{k}: missing {missing}, need at least {minimum} rows")
    for p in [args.actor, args.critic, args.encoder]:
        if p and not (p / "config.json").is_file():
            raise FileNotFoundError(p / "config.json")
    from omegaconf import OmegaConf
    from recipe.tree_ppo.main_tree_ppo import main as run
    from recipe.tree_ppo.tree_tools.mcts_branching import MctsBranchingConfig
    from recipe.tree_ppo.tasks import get_task
    from recipe.tree_ppo.tree_ppo_ray_trainer import VerlNativeTurnCriticPPOTrainer

    MctsBranchingConfig.from_dict(cfg["trainer"]["mcts_branching"])
    get_task(args.task)
    if args.check:
        print(
            "Data schema, configuration and trainer imports passed. GPU and services were not checked."
        )
        return
    import torch

    if torch.cuda.device_count() < args.gpus:
        raise RuntimeError("Not enough visible CUDA devices")
    folder = Path(cfg["trainer"]["default_local_dir"])
    folder.mkdir(exist_ok=False, parents=True)
    (folder / "run.json").write_text(json.dumps(cfg, indent=2))
    run(OmegaConf.create(cfg))


if __name__ == "__main__":
    main()
