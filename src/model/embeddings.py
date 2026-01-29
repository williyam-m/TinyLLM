"""
Embedding Layers for TinyLLM

Implements token and positional embeddings for the transformer model.
"""

import torch
import torch.nn as nn
import math


class TokenEmbedding(nn.Module):
    """Token embedding layer that maps token IDs to dense vectors."""
    
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Token IDs of shape [batch_size, seq_len]
        Returns:
            Token embeddings of shape [batch_size, seq_len, d_model]
        """
        return self.embedding(x)


class PositionalEmbedding(nn.Module):
    """Learnable positional embeddings (GPT-2 style)."""
    
    def __init__(self, max_seq_len: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(max_seq_len, d_model)
    
    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Args:
            seq_len: Length of the s`equence
            device: Device to create positions on
        Returns:
            Positional embeddings of shape [1, seq_len, d_model]
        """
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        return self.embedding(positions)


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding (original Transformer paper).
    Fixed, not learnable.
    """
    
    def __init__(self, max_seq_len: int, d_model: int):
        super().__init__()
        
        # Create positional encoding matrix
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter, but should be saved)
        self.register_buffer("pe", pe.unsqueeze(0))
    
    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Args:
            seq_len: Length of the sequence
            device: Device (not used, buffer is already on correct device)
        Returns:
            Positional encodings of shape [1, seq_len, d_model]
        """
        return self.pe[:, :seq_len]


class TransformerEmbedding(nn.Module):
    """
    Combined token + positional embedding layer.
    
    This is the input layer for the transformer that converts token IDs
    into dense representations with positional information.
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_len: int,
        dropout: float = 0.1,
        use_learned_pos: bool = True,
    ):
        super().__init__()
        
        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        
        if use_learned_pos:
            self.pos_embedding = PositionalEmbedding(max_seq_len, d_model)
        else:
            self.pos_embedding = SinusoidalPositionalEncoding(max_seq_len, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Token IDs of shape [batch_size, seq_len]
        Returns:
            Embeddings of shape [batch_size, seq_len, d_model]
        """
        seq_len = x.size(1)
        
        # Get token embeddings
        tok_emb = self.token_embedding(x)
        
        # Get positional embeddings
        pos_emb = self.pos_embedding(seq_len, x.device)
        
        # Combine and apply dropout
        return self.dropout(tok_emb + pos_emb)
