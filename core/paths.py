"""Centralized repository-relative path helpers for results and dataset caches.

Override the base output root with the ``AUCTION_CLM_RESULTS_DIR`` environment
variable (defaults to ``<repo_root>/results``).
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def results_root() -> Path:
    """Return the root directory for experiment outputs and cached datasets."""
    env = os.environ.get("AUCTION_CLM_RESULTS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return REPO_ROOT / "results"


def results_dir(*parts: str) -> Path:
    """Return a subdirectory under ``results_root()``."""
    return results_root().joinpath(*parts)


def data_cache_dir(*parts: str) -> Path:
    """Return a dataset cache directory under ``results_root()``."""
    return results_root().joinpath(*parts)
