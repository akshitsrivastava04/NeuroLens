"""NeuroLens: hook-free mechanistic interpretability by graph rewriting.

The public API is exactly the names in __all__. Anything else may change without notice.
"""
from importlib.metadata import PackageNotFoundError, version

from neurolens.adapters import (
    LLAMA_LIKE, Adapter, get_adapter, is_supported, register_adapter, supported_families,
)
from neurolens.core.runtime import Harness
from neurolens.utils.progress import Cancelled
from neurolens.read.stats import activation_stats
try:
    __version__ = version("neurolens-interp")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = ["__version__", "Harness", "Adapter", "LLAMA_LIKE", "get_adapter", "register_adapter",
           "supported_families", "is_supported", "Cancelled", "activation_stats"]
