"""Top-level module exports for pipeline packages."""

import os

from . import models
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
