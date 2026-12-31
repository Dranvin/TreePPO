"""Resolve movable critic checkpoint backbones without importing GPU libraries."""

from pathlib import Path


def resolve_critic_backbone(checkpoint, config):
    checkpoint = Path(checkpoint)
    bundled = checkpoint / "backbone"
    if config.get("train_backbone") and (bundled / "config.json").is_file():
        # Prefer the trained weights bundled with a relocated checkpoint.
        return str(bundled.resolve())
    raw = str(config["base_model_path"])
    path = Path(raw)
    if path.is_absolute():
        if not path.exists():
            raise FileNotFoundError(
                f"Critic backbone missing: {path}; expected bundled backbone under {checkpoint}"
            )
        return str(path)
    relative = checkpoint / path
    if relative.exists():
        return str(relative.resolve())
    # Frozen/head-only checkpoints may reference an existing path or HF repo ID.
    return raw
