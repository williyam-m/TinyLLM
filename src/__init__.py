"""TinyLLM Package - Main Entry Point."""

from .model import TinyLLM, TinyLLMConfig
from .tokenizer import Tokenizer
from .training import Trainer, train_model
from .inference import Generator

__version__ = "1.0.0"

__all__ = [
    "TinyLLM",
    "TinyLLMConfig",
    "Tokenizer",
    "Trainer",
    "train_model",
    "Generator",
]
