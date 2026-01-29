"""
TinyLLM Model Configuration

Defines all hyperparameters for the GPT-style decoder-only transformer.
"""

from dataclasses import dataclass
from typing import Optional
import yaml
import os


@dataclass
class TinyLLMConfig:
    """Configuration for TinyLLM model architecture."""
    
    # Model architecture
    vocab_size: int = 50257          # GPT-2 vocabulary size (using tiktoken)
    max_seq_len: int = 256           # Maximum sequence length (context window)
    d_model: int = 384               # Embedding dimension / hidden size
    n_layers: int = 6                # Number of transformer decoder blocks
    n_heads: int = 6                 # Number of attention heads
    d_ff: int = 1536                 # Feed-forward hidden dimension (4 * d_model)
    dropout: float = 0.1             # Dropout probability
    
    # Derived parameters
    head_dim: Optional[int] = None   # Dimension per attention head (d_model / n_heads)
    
    # Special tokens (using tiktoken gpt2 encoding)
    pad_token_id: int = 50256        # <|endoftext|> token
    eos_token_id: int = 50256        # <|endoftext|> token
    
    # Training
    use_bias: bool = False           # Use bias in linear layers (GPT-2 style: False)
    layer_norm_eps: float = 1e-5     # Layer normalization epsilon
    
    def __post_init__(self):
        """Calculate derived parameters."""
        if self.head_dim is None:
            assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
            self.head_dim = self.d_model // self.n_heads
        
        if self.d_ff is None:
            self.d_ff = 4 * self.d_model
    
    @classmethod
    def from_yaml(cls, path: str) -> "TinyLLMConfig":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict.get("model", config_dict))
    
    def save(self, path: str) -> None:
        """Save configuration to YAML file."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.__dict__, f, default_flow_style=False)
    
    @classmethod
    def tiny(cls) -> "TinyLLMConfig":
        """Tiny configuration for quick testing (~1M parameters)."""
        return cls(
            d_model=128,
            n_layers=4,
            n_heads=4,
            d_ff=512,
            max_seq_len=128,
        )
    
    @classmethod
    def small(cls) -> "TinyLLMConfig":
        """Small configuration (~10M parameters)."""
        return cls(
            d_model=256,
            n_layers=6,
            n_heads=8,
            d_ff=1024,
            max_seq_len=256,
        )
    
    @classmethod
    def medium(cls) -> "TinyLLMConfig":
        """Medium configuration (~45M parameters)."""
        return cls(
            d_model=512,
            n_layers=8,
            n_heads=8,
            d_ff=2048,
            max_seq_len=512,
        )
