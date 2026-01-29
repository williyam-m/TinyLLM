"""
Transformer Decoder Block for TinyLLM

Implements a single decoder layer with pre-norm architecture (GPT-2/3 style).
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from .attention import CausalSelfAttention
from .feedforward import FeedForward


class TransformerBlock(nn.Module):
    """
    Single Transformer Decoder Block.
    
    Uses Pre-LayerNorm architecture (GPT-2/3 style):
    x -> LayerNorm -> Attention -> + -> LayerNorm -> FFN -> +
         |_________________________|    |__________________|
              (residual)                     (residual)
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        max_seq_len: int,
        dropout: float = 0.1,
        use_bias: bool = False,
        layer_norm_eps: float = 1e-5,
    ):
        super().__init__()
        
        # Pre-attention layer norm
        self.ln1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        
        # Multi-head causal self-attention
        self.attn = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
            use_bias=use_bias,
        )
        
        # Pre-FFN layer norm
        self.ln2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        
        # Feed-forward network
        self.ffn = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            use_bias=use_bias,
        )
    
    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass of the transformer block.
        
        Args:
            x: Input tensor of shape [batch_size, seq_len, d_model]
            kv_cache: Optional KV cache for efficient inference
        
        Returns:
            output: Output tensor of shape [batch_size, seq_len, d_model]
            new_kv_cache: Updated KV cache
        """
        # Self-attention with residual connection
        attn_out, new_kv_cache = self.attn(self.ln1(x), kv_cache)
        x = x + attn_out
        
        # FFN with residual connection
        x = x + self.ffn(self.ln2(x))
        
        return x, new_kv_cache
