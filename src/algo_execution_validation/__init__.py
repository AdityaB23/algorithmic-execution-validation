"""Synthetic algorithmic execution and model-validation research prototype."""

from .config import ProjectConfig
from .pipeline import run_project

__all__ = ["ProjectConfig", "run_project"]
__version__ = "1.0.0"
