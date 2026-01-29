"""
Feed-Forward Network (MLP) for TinyLLM

Implements the position-wise feed-forward network used in transformers.
"""

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.
    
    Standard transformer FFN: Linear -> GELU -> Linear
    With expansion factor of 4x (d_model -> 4*d_model -> d_model)
    """
    
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        use_bias: bool = False,
    ):
        super().__init__()
        
        self.fc1 = nn.Linear(d_model, d_ff, bias=use_bias)
        self.fc2 = nn.Linear(d_ff, d_model, bias=use_bias)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input of shape [batch_size, seq_len, d_model]
        Returns:
            Output of shape [batch_size, seq_len, d_model]
        """
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class SwiGLU(nn.Module):
    """
    SwiGLU Feed-Forward Network (used in LLaMA, PaLM).
    
    SwiGLU: (x * W1) ⊙ Swish(x * W_gate) * W2
    More expressive than standard FFN, but uses more parameters.
    """
    
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        use_bias: bool = False,
    ):
        super().__init__()
        
        # For SwiGLU, we typically use 2/3 of the hidden dim
        # to keep parameter count similar to standard FFN
        hidden_dim = int(2 * d_ff / 3)
        
        self.w1 = nn.Linear(d_model, hidden_dim, bias=use_bias)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=use_bias)
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=use_bias)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input of shape [batch_size, seq_len, d_model]
        Returns:
            Output of shape [batch_size, seq_len, d_model]
        """
        # SwiGLU: (x * W1) ⊙ SiLU(x * W_gate) * W2
        gate = torch.nn.functional.silu(self.w_gate(x))
        x = self.w1(x) * gate
        x = self.w2(x)
        x = self.dropout(x)
        return x
