"""Megatron weight-loader registry.

Only used by ``verl.utils.model.load_megatron_model_weights`` (megatron-strategy
training). The FSDP path this project uses never imports or calls this. The
megatron weight loaders are not vendored in this tree; calling ``get_weight_loader``
raises a clear error rather than silently mis-loading weights.
"""


def get_weight_loader(arch: str):
    raise NotImplementedError(
        f"get_weight_loader({arch!r}) is a megatron-only code path that was not vendored "
        f"in this verl checkout. FSDP training (actor.strategy=fsdp) does not use it."
    )


def get_weight_saver(arch: str):
    raise NotImplementedError(
        f"get_weight_saver({arch!r}) is a megatron-only code path that was not vendored "
        f"in this verl checkout. FSDP training (actor.strategy=fsdp) does not use it."
    )
