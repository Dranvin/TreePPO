"""External-lib hook that installs Tree-PPO's actor implementation."""

from __future__ import annotations

import verl.workers.actor as actor_package
import verl.workers.actor.dp_actor as dp_actor_module

from recipe.tree_ppo.core_tree_ppo import CriticTreeDataParallelPPOActor


actor_package.DataParallelPPOActor = CriticTreeDataParallelPPOActor
dp_actor_module.DataParallelPPOActor = CriticTreeDataParallelPPOActor
