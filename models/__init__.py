"""ChessMamba models. Kernel-dependent symbols are loaded on first use."""

__all__ = [
    "ChessMambaBCD",
    "ChessMambaSCD",
    "ChessMambaMCD",
    "DEFAULT_PRETRAINED",
    "PRETRAINED_MIRROR",
    "PRETRAINED_PAGE",
    "PRETRAINED_URL",
    "build_model",
    "resolve_pretrained_path",
]

_MODEL_EXPORTS = {"ChessMambaBCD", "ChessMambaSCD", "ChessMambaMCD", "build_model"}
_PRETRAINED_EXPORTS = {
    "DEFAULT_PRETRAINED",
    "PRETRAINED_MIRROR",
    "PRETRAINED_PAGE",
    "PRETRAINED_URL",
    "resolve_pretrained_path",
}


def __getattr__(name):
    if name in _MODEL_EXPORTS:
        from . import chessmamba

        return getattr(chessmamba, name)
    if name in _PRETRAINED_EXPORTS:
        from . import pretrained

        return getattr(pretrained, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
