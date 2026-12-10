"""Register the verl-tinker custom_from_config extension DTO in the trusted client.

Accepts the active tinker module and extends allowed request types without mutating installed packages or standard losses.
Example: enable_recipe_loss(tinker), invoked only when a custom recipe objective is configured.
"""
from typing import Literal, get_args


def enable_recipe_loss(tinker):
    base = tinker.types.ForwardBackwardInput
    names = set(get_args(base.model_fields["loss_fn"].annotation))
    if "custom_from_config" in names:
        return
    expected = {"cross_entropy", "importance_sampling", "ppo", "cispo", "dro"}
    if names != expected:
        raise TypeError(f"Unreviewed Tinker loss DTOs: {sorted(names)}")

    class RecipeForwardBackwardInput(base):
        loss_fn: Literal["cross_entropy", "importance_sampling", "ppo", "cispo", "dro", "custom_from_config"]

    tinker.types.ForwardBackwardInput = RecipeForwardBackwardInput
