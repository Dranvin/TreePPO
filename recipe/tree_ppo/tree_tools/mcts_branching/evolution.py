"""RL-evolution instrumentation over the Tree Value Memory (measurement-only).

Given one PPO step's round-1 rollouts for a single question (their final returns
and the node-id walks they took through that question's SemanticTree), compute a
per-(prompt, step) evolution record:

  * ``V_step``   — mean final return over ALL of this step's rollouts for the prompt
                   (round-1 trunk + round-2 branches). This is the prompt's value AS
                   THE RL PROCESS ACTUALLY SAW IT this epoch, and is the intended
                   basis for trainability (``T_hat`` / ``T_star``): round-1 alone is
                   only 2 samples, so a round-1-only value has 3 possible levels and
                   its epoch-to-epoch delta is dominated by sampling noise / mean
                   reversion rather than real change.
  * ``V_fresh``  — mean final return of this step's round-1 rollouts only (the
                   unbiased on-policy estimate; kept for comparison + back-compat).
  * ``V_r2``     — mean final return over the round-2 branch rollouts only (so the
                   within-step branching lift ``V_r2 - V_fresh`` is computable).
  * ``V_memory`` — the question root's all-time ``value_mean`` (memory's aggregate).
  * ``G_e``      — Actionable Value Gap: max over fresh-visited nodes of
                   ``rho(u) * g(u)``, where ``rho(u)`` is the fraction of fresh
                   rollouts through ``u`` and ``g(u)`` is the node opportunity gap
                   (best sufficiently-visited child value_mean minus u's). It
                   measures value already discovered in memory but not yet
                   exploited by the current policy.  ``u_star`` marks where.
  * ``D_e``      — Behavioral Diversity: mean pairwise tree distance among the
                   round-1 action-traces (how semantically dispersed the tool-use
                   paths are; distinct from token entropy).
  * ``D_e_all``  — same, over round-1 + round-2 traces. With n_agent=2 the round-1
                   ``D_e`` is a SINGLE pairwise distance (60%+ of it saturates at
                   1.0), so ``D_e_all`` is the higher-resolution variant.

``rho`` (and hence ``G_e``) stays on the ROUND-1 walks on purpose: it means "how
much of what the current policy does unprompted passes through u". Round-2 walks
are forced continuations from a *selected* node, so folding them in would bias
``rho`` toward whatever the selector picked.

``T_hat`` (online trainability estimate) and ``T_star`` (realized trainability,
h epochs later) are NOT computed here — they are pure functions of the logged
``V_fresh`` time-series per qid and are computed offline (see
``explore/analyze_evolution.py``). Keeping them offline is the "simple but
effective" choice: the trainer only appends one raw record per (qid, step).

These functions are pure (no I/O, no torch) so they unit-test in isolation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


def tree_distance(walk_i: Sequence[str], walk_j: Sequence[str]) -> float:
    """Semantic-tree distance between two action-traces.

    ``d = 1 - 2*lca / (T_i + T_j)`` where ``T`` is the action-trace length and
    ``lca`` is the shared action-prefix length (LCA depth). Walks are node-id
    lists from the starting node (``walk[0]`` = root/start; each later entry is
    the node after one more action), so ``T = len(walk) - 1`` and ``lca`` =
    (length of common node-id prefix) - 1.

    Identical traces -> 0.0; traces that diverge at the first action -> 1.0.
    Two root-only traces (no actions) -> 0.0 by convention.
    """
    t_i = max(len(walk_i) - 1, 0)
    t_j = max(len(walk_j) - 1, 0)
    if t_i + t_j == 0:
        return 0.0
    common = 0
    for a, b in zip(walk_i, walk_j):
        if a == b:
            common += 1
        else:
            break
    lca = max(common - 1, 0)
    return 1.0 - (2.0 * lca) / (t_i + t_j)


def mean_pairwise_tree_distance(walks: Sequence[Sequence[str]]) -> float:
    """Mean of ``tree_distance`` over all unordered pairs of walks (0 if <2)."""
    n = len(walks)
    if n < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += tree_distance(walks[i], walks[j])
            pairs += 1
    return total / pairs if pairs else 0.0


def compute_evolution_record(
    qid: str,
    r1_returns: Sequence[float],
    r1_walks: Sequence[Sequence[str]],
    tree: Optional[Any],
    *,
    r2_returns: Optional[Sequence[float]] = None,
    r2_walks: Optional[Sequence[Sequence[str]]] = None,
    min_visit: int = 2,
    step: Optional[int] = None,
    budget: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Build one per-(prompt, step) evolution record.

    Args:
        qid: question id.
        r1_returns: this step's round-1 final returns for ``qid`` (one per rollout).
        r1_walks: aligned node-id walks (``SemanticTree.insert_rollout`` output).
        tree: the question's SemanticTree (post-write is fine — ``opportunity_gap``
            reads value_mean; a handful of fresh visits barely move a
            sufficiently-visited node, and ``min_visit`` guards low-visit noise).
            May be ``None`` (gaps default to 0).
        r2_returns: this step's round-2 (branch) final returns for ``qid``. Folded
            into ``V_step`` — the value the RL process actually saw this epoch —
            which is what trainability should be measured on. Omit for round-1-only
            behaviour (back-compat).
        r2_walks: round-2 node-id walks, used only for ``D_e_all``.
        min_visit: minimum child visit_count to count as a supported branch (guards
            single-lucky-success false gaps under binary rewards).
        step / budget: optional passthrough fields recorded for offline analysis.

    Returns a JSON-able dict, or ``None`` when there are no round-1 rollouts.
    """
    n = len(r1_returns)
    if n == 0:
        return None

    v_fresh = float(sum(float(r) for r in r1_returns) / n)
    v_memory = float(tree.root().value_mean) if tree is not None else 0.0

    # V_step: value over ALL of this step's rollouts for the prompt (trunk + branch).
    r2_list = [float(r) for r in (r2_returns or [])]
    n_r2 = len(r2_list)
    v_r2 = (sum(r2_list) / n_r2) if n_r2 else None
    v_step = float((sum(float(r) for r in r1_returns) + sum(r2_list)) / (n + n_r2))

    # Fresh reachability: how many of this step's walks pass through each node.
    fresh_count: Dict[str, int] = {}
    for walk in r1_walks:
        for nid in walk:
            fresh_count[nid] = fresh_count.get(nid, 0) + 1

    g_e = 0.0
    u_star: Optional[str] = None
    g_star = 0.0
    rho_star = 0.0
    for nid, cnt in fresh_count.items():
        rho = cnt / n
        gap = 0.0
        if tree is not None:
            gap, _ = tree.opportunity_gap(nid, min_visit=min_visit)
        score = rho * gap
        if score > g_e:
            g_e = score
            u_star = nid
            g_star = float(gap)
            rho_star = float(rho)

    d_e = mean_pairwise_tree_distance(r1_walks)
    all_walks = list(r1_walks) + [list(w) for w in (r2_walks or [])]
    d_e_all = mean_pairwise_tree_distance(all_walks)

    rec: Dict[str, Any] = {
        "qid": str(qid),
        "n": int(n),  # round-1 count (back-compat)
        "n_r2": int(n_r2),
        "n_all": int(n + n_r2),
        "V_step": v_step,  # <- basis for T_hat / T_star
        "V_fresh": v_fresh,  # round-1 only (unbiased on-policy)
        "V_r2": v_r2,
        "V_memory": v_memory,
        "G_e": float(g_e),
        "u_star": u_star,
        "g_star": g_star,
        "rho_star": rho_star,
        "D_e": float(d_e),
        "D_e_all": float(d_e_all),
    }
    if step is not None:
        rec["step"] = int(step)
    if budget is not None:
        rec["budget"] = float(budget)
    return rec


__all__ = ["tree_distance", "mean_pairwise_tree_distance", "compute_evolution_record"]
