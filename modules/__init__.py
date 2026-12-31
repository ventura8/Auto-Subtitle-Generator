"""Top-level module exports for pipeline packages."""

import importlib
import os

from .configuration import config
from .configuration.version import __version__

__all__ = [
    "__version__",
    "config",
    "models",
]

# transformers 5.27+ otherwise asks Hugging Face, layer by layer, for replacement kernels: unpinned
# remote code, and a network wait of minutes after the weights are loaded. Workers inherit this.
os.environ["USE_HUB_KERNELS"] = "NO"


def __getattr__(name):
    """Load ``models`` on first use: it brings torch, and the text interface opens without it."""
    if name == "models":
        return importlib.import_module(".models", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
