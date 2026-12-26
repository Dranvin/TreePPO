"""Snapshot & restore for MctsBranchingPlugin state (trees + embed_cache).

Layout convention (caller-enforced, see `scripts/run_critictree_ppo_mcts_branching_gpu0123_prod.sh`):

    <run_dir>/mcts_state/live/trees/q_*.{json,npz}     # online-mutated by plugin
    <run_dir>/mcts_state/live/embed_cache.npz          # online-mutated by plugin
    <run_dir>/mcts_state/snapshots/global_step_N/      # per-ckpt snapshot
        trees/q_*.{json,npz}
        embed_cache.npz

Snapshot semantics: at save_freq tick, flush plugin → copy live dir → snapshot dir.
Restore semantics: at resume, clear plugin in-memory state → wipe live dir → copy
snapshot back → tell plugin to re-init from disk on next access (it does this lazily
since `QuestionTreeStore.__contains__` checks `_json_path(qid).exists()`).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .integration import MctsBranchingPlugin


def snapshot_plugin_state(
    plugin: "MctsBranchingPlugin", snapshot_dir: str | Path
) -> dict:
    """Flush plugin's in-memory state to disk, then atomically install live state at snapshot_dir.

    Atomicity: stage into <snapshot_dir>.staging/, then os.replace the whole dir
    over <snapshot_dir>. On exception, .staging is cleaned up and the previous
    snapshot is left untouched.
    """
    snapshot_dir = Path(snapshot_dir)
    snapshot_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = snapshot_dir.with_name(snapshot_dir.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)

    tree_store = plugin.tree_store
    # If a background tree-flush (async_tree_flush) is in flight, finish it before
    # we flush + copy files, otherwise the two writers race on the same tree files.
    join = getattr(plugin, "join_pending_flush", None)
    if callable(join):
        join()
    flushed = tree_store.flush(also_flush_embed_cache=True)

    try:
        (staging / "trees").mkdir(parents=True, exist_ok=True)
        n_tree_files = 0
        live_trees_dir = tree_store.disk_root
        if live_trees_dir.exists():
            for p in live_trees_dir.iterdir():
                if (
                    p.is_file()
                    and (p.suffix in {".json", ".npz"})
                    and p.name.startswith("q_")
                ):
                    shutil.copy2(p, staging / "trees" / p.name)
                    n_tree_files += 1

        live_embed = tree_store.embed_cache.persist_path
        n_embed = 0
        if live_embed is not None and live_embed.exists():
            shutil.copy2(live_embed, staging / "embed_cache.npz")
            n_embed = 1

        if snapshot_dir.exists():
            shutil.rmtree(snapshot_dir)
        os.replace(staging, snapshot_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise

    return {
        "flushed_trees": flushed,
        "snapshot_tree_files": n_tree_files,
        "snapshot_embed_cache": n_embed,
        "snapshot_dir": str(snapshot_dir),
    }


def restore_plugin_state(
    plugin: "MctsBranchingPlugin", snapshot_dir: str | Path
) -> dict:
    """Restore plugin live state from a previously-taken snapshot.

    Atomicity: build a fresh `<live>.restore_staging/` from the snapshot, then
    `os.replace` it over the current live dir. The previous live dir is moved
    aside to `<live>.bak`, then deleted on success — so a crash mid-restore
    leaves either the old live (rollback) or the new live (commit), never a
    half-merged state. Embed cache replacement uses `os.replace` (single file).
    """
    snapshot_dir = Path(snapshot_dir)
    if not snapshot_dir.exists():
        raise FileNotFoundError(f"snapshot_dir does not exist: {snapshot_dir}")

    tree_store = plugin.tree_store

    tree_store._cache.clear()
    tree_store._dirty.clear()
    tree_store._needs_lazy_embed.clear()
    if hasattr(tree_store.embed_cache, "_cache"):
        tree_store.embed_cache._cache.clear()

    live_trees_dir = tree_store.disk_root
    staging = live_trees_dir.with_name(live_trees_dir.name + ".restore_staging")
    backup = live_trees_dir.with_name(live_trees_dir.name + ".bak")
    if staging.exists():
        shutil.rmtree(staging)
    if backup.exists():
        shutil.rmtree(backup)

    staging.mkdir(parents=True, exist_ok=True)
    snap_trees_dir = snapshot_dir / "trees"
    n_tree_files = 0
    if snap_trees_dir.exists():
        for p in snap_trees_dir.iterdir():
            if (
                p.is_file()
                and (p.suffix in {".json", ".npz"})
                and p.name.startswith("q_")
            ):
                shutil.copy2(p, staging / p.name)
                n_tree_files += 1

    try:
        if live_trees_dir.exists():
            os.replace(live_trees_dir, backup)
        os.replace(staging, live_trees_dir)
    except Exception:
        # rollback: if we already moved live → backup, move it back
        if backup.exists() and not live_trees_dir.exists():
            os.replace(backup, live_trees_dir)
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)

    live_embed = tree_store.embed_cache.persist_path
    n_embed = 0
    if live_embed is not None:
        snap_embed = snapshot_dir / "embed_cache.npz"
        live_embed.parent.mkdir(parents=True, exist_ok=True)
        if snap_embed.exists():
            tmp_embed = live_embed.with_suffix(live_embed.suffix + ".restore.tmp")
            shutil.copy2(snap_embed, tmp_embed)
            os.replace(tmp_embed, live_embed)
            n_embed = 1
            tree_store.embed_cache._load_from_disk(live_embed)
        elif live_embed.exists():
            live_embed.unlink()

    return {
        "restored_tree_files": n_tree_files,
        "restored_embed_cache": n_embed,
        "snapshot_dir": str(snapshot_dir),
    }
