"""Transformers monkey-patch for Ulysses sequence parallelism (reconstructed).

verl calls ``apply_monkey_patch`` **only** when
``ulysses_sequence_parallel_size > 1`` (see verl/workers/fsdp_workers.py). It
rewrites the HF attention forward so flash-attn's varlen path all-gathers
q/k/v across the sequence-parallel group.

This project runs with ``ulysses_sequence_parallel_size == 1`` (the default), so
this function is never invoked, and ordinary remove-padding is handled inside
verl's own actor/critic forward. The full Ulysses attention patch was not
vendored in this tree; rather than silently no-op (which would produce wrong
gradients under SP), we raise a clear error if it is ever actually needed.
"""


def apply_monkey_patch(model_config, verbose: bool = False):
    model_type = getattr(model_config, "model_type", "<unknown>")
    raise NotImplementedError(
        "verl.models.transformers.monkey_patch.apply_monkey_patch was reached for "
        f"model_type={model_type!r}. This patch is only required for Ulysses sequence "
        "parallelism (ulysses_sequence_parallel_size > 1) and was not vendored in this "
        "verl checkout. Set actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 "
        "(the default) to use standard remove-padding without this patch."
    )
