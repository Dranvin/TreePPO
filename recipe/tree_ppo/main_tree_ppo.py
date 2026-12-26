"""Tree-PPO turn-level critic PPO entrypoint."""

from __future__ import annotations

import importlib
import os
import pathlib
from pprint import pprint

import hydra
import ray
from omegaconf import OmegaConf


def _patch_reward_manager_for_asearcher() -> None:
    """Let Search-R1's QA reward manager score ASearcher QA sources."""
    from verl.trainer import main_ppo_format
    from verl.utils.reward_score import qa_em_format

    original_select = main_ppo_format._select_rm_score_fn

    def select_rm_score_fn(data_source):
        if str(data_source).startswith("asearcher_"):
            return qa_em_format.compute_score_em
        return original_select(data_source)

    main_ppo_format._select_rm_score_fn = select_rm_score_fn


def main(config):
    if not ray.is_initialized():
        ray_address = os.environ.get("CRITICTREE_RAY_ADDRESS", "local")
        runtime_env_vars = {
            "TOKENIZERS_PARALLELISM": "true",
            "NCCL_DEBUG": "WARN",
        }
        for name in ("PYTHONPATH",):
            value = os.environ.get(name)
            if value:
                runtime_env_vars[name] = value
        ray_init_kwargs = dict(
            address=ray_address,
            include_dashboard=False,
            runtime_env={"env_vars": runtime_env_vars},
        )
        # On high-core machines (e.g. 192 cores) with the Python env on a slow
        # network filesystem (JuiceFS), Ray prestarts ~num_cpus idle workers, each
        # importing ray/torch from the network mount concurrently. That thrashes the
        # FS, workers miss their registration timeout, the raylet enters a spawn-retry
        # storm, and even the driver's own connect() is starved → ray.init() hangs.
        # Cap the logical CPU count to tame the prestart pool (GPUs are unaffected).
        if ray_address == "local":
            ray_init_kwargs["num_cpus"] = int(os.environ.get("RAY_NUM_CPUS", "32"))
            # Allow two independent GPU jobs to coexist on one host.  A dedicated
            # Ray temp root prevents this local cluster from sharing
            # ``/tmp/ray/session_latest`` state with an already-running job on the
            # other GPUs.  This is opt-in so historical launchers are unchanged.
            ray_temp_dir = os.environ.get("CRITICTREE_RAY_TEMP_DIR", "").strip()
            if ray_temp_dir:
                ray_init_kwargs["_temp_dir"] = ray_temp_dir
        ray.init(**ray_init_kwargs)
    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    from verl.single_controller.ray import RayWorkerGroup
    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role
    from verl.utils import hf_tokenizer
    from verl.utils.fs import copy_local_path_from_hdfs
    from verl.workers.fsdp_workers import ActorRolloutRefWorker
    from recipe.tree_ppo.tree_ppo_ray_trainer import (
        TurnCriticPPOTrainer,
        VerlNativeTurnCriticPPOTrainer,
    )

    _patch_reward_manager_for_asearcher()

    pprint(OmegaConf.to_container(config, resolve=True))
    OmegaConf.resolve(config)

    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)
    tokenizer = hf_tokenizer(local_path)

    if config.actor_rollout_ref.actor.strategy != "fsdp":
        raise NotImplementedError(
            "Tree-PPO turncritic entrypoint currently supports fsdp actor workers."
        )

    role_worker_mapping = {
        Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        Role.RefPolicy: ray.remote(ActorRolloutRefWorker),
    }

    global_pool_id = "global_pool"
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }

    # Reward managers are built by the active task spec (default: search). The
    # search task contains the exact 3-way selection (em_binary / shaped / ASearcher)
    # this used to do inline; webshop will supply its env-reward manager (B3).
    from recipe.tree_ppo.tasks import get_task

    task_name = str(config.get("task", "search")).lower()
    reward_fn, val_reward_fn = get_task(task_name).build_reward_managers(
        config, tokenizer
    )

    resource_pool_manager = ResourcePoolManager(
        resource_pool_spec=resource_pool_spec, mapping=mapping
    )
    trainer_cls = VerlNativeTurnCriticPPOTrainer
    trainer = trainer_cls(
        config=config,
        tokenizer=tokenizer,
        role_worker_mapping=role_worker_mapping,
        resource_pool_manager=resource_pool_manager,
        ray_worker_group_cls=RayWorkerGroup,
        reward_fn=reward_fn,
        val_reward_fn=val_reward_fn,
    )
    trainer.init_workers()
    trainer.fit()
