"""
Multi-Head Causal Self-Attention for TinyLLM

Implements the core attention mechanism for the decoder-only transformer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class CausalSelfAttention(nn.Module):
    """
    Multi-Head Causal (Masked) Self-Attention.
    
    This is the core attention mechanism used in GPT-style models.
    It uses a causal mask to prevent attending to future tokens.
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int,
        dropout: float = 0.1,
        use_bias: bool = False,
    ):
        super().__init__()
        
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        # Combined QKV projection for efficiency
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=use_bias)
        
        # Output projection
        self.out_proj = nn.Linear(d_model, d_model, bias=use_bias)
        
        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Causal mask - register as buffer
        # Lower triangular matrix of ones (use bool for efficiency)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, max_seq_len, max_seq_len))
    
    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass of causal self-attention.
        
        Args:
            x: Input tensor of shape [batch_size, seq_len, d_model]
            kv_cache: Optional tuple of (cached_keys, cached_values) for inference
        
        Returns:
            output: Attention output of shape [batch_size, seq_len, d_model]
            new_kv_cache: Updated KV cache for next step
        """
        batch_size, seq_len, _ = x.shape
        
        # Compute Q, K, V projections
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Reshape for multi-head attention
        # [batch, seq, d_model] -> [batch, n_heads, seq, head_dim]
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        
        # Handle KV cache for efficient inference
        if kv_cache is not None:
            cached_k, cached_v = kv_cache
            k = torch.cat([cached_k, k], dim=2)
            v = torch.cat([cached_v, v], dim=2)
        
        new_kv_cache = (k, v)
        
        # Compute attention scores
        # [batch, n_heads, seq_q, head_dim] @ [batch, n_heads, head_dim, seq_k]
        # -> [batch, n_heads, seq_q, seq_k]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Apply causal mask
        kv_len = k.size(2)
        q_len = q.size(2)
        
        # Get the appropriate slice of the causal mask
        causal_mask = self.causal_mask[:, :, kv_len - q_len:kv_len, :kv_len]
        attn_scores = attn_scores.masked_fill(~causal_mask, float("-inf"))
        
        # Softmax and dropout
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)
        
        # Apply attention to values
        # [batch, n_heads, seq_q, seq_k] @ [batch, n_heads, seq_k, head_dim]
        # -> [batch, n_heads, seq_q, head_dim]
        attn_output = torch.matmul(attn_probs, v)
        
        # Reshape back
        # [batch, n_heads, seq, head_dim] -> [batch, seq, d_model]
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        # Output projection and dropout
        output = self.resid_dropout(self.out_proj(attn_output))
        
        return output, new_kv_cache
