"""Modal platform entry point; pure configuration modules avoid importing the optional Modal SDK.

Harbor configs reference harbor_envs.modal:ModalEnvironment.
"""

__all__ = ["ModalEnvironment"]


def __getattr__(name: str):
    if name == "ModalEnvironment":
        from harbor_envs.modal.environment import ModalEnvironment
        return ModalEnvironment
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
