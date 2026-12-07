"""NeuroLens: hook-free mechanistic interpretability by graph rewriting.

The public API is exactly the names in __all__. Anything else may change without notice.
"""
from importlib.metadata import PackageNotFoundError, version

from neurolens.adapters import Adapter, LLAMA_LIKE, get_adapter, register_adapter
from neurolens.core.runtime import Harness

try:
    __version__ = version("neurolens-interp")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = ["__version__", "Harness", "Adapter", "LLAMA_LIKE", "get_adapter", "register_adapter"]
