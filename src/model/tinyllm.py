"""
TinyLLM - Main Model Class

A GPT-style decoder-only transformer language model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Dict, Any
import os

from .config import TinyLLMConfig
from .embeddings import TransformerEmbedding
from .transformer_block import TransformerBlock


class TinyLLM(nn.Module):
    """
    TinyLLM: A decoder-only transformer language model.
    
    Architecture (GPT-2/3 style):
    1. Token + Positional Embeddings
    2. N x Transformer Decoder Blocks (Pre-LayerNorm)
    3. Final Layer Normalization
    4. Language Model Head (Linear projection to vocabulary)
    """
    
    def __init__(self, config: TinyLLMConfig):
        super().__init__()
        self.config = config
        
        # Input embeddings (token + position)
        self.embeddings = TransformerEmbedding(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
        )
        
        # Transformer decoder blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=config.d_model,
                n_heads=config.n_heads,
                d_ff=config.d_ff,
                max_seq_len=config.max_seq_len,
                dropout=config.dropout,
                use_bias=config.use_bias,
                layer_norm_eps=config.layer_norm_eps,
            )
            for _ in range(config.n_layers)
        ])
        
        # Final layer normalization
        self.ln_f = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        
        # Language model head
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # Weight tying: share weights between token embeddings and lm_head
        self.lm_head.weight = self.embeddings.token_embedding.embedding.weight
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Report model size
        self._num_params = sum(p.numel() for p in self.parameters())
    
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize weights using GPT-2 style initialization."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)
    
    @property
    def num_parameters(self) -> int:
        """Return the number of parameters in the model."""
        return self._num_params
    
    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        """
        Forward pass of TinyLLM.
        
        Args:
            input_ids: Token IDs of shape [batch_size, seq_len]
            kv_cache: Optional list of KV caches for each layer
        
        Returns:
            logits: Output logits of shape [batch_size, seq_len, vocab_size]
            new_kv_cache: Updated KV cache for each layer
        """
        # Get embeddings
        x = self.embeddings(input_ids)
        
        # Pass through transformer blocks
        new_kv_cache = []
        for i, block in enumerate(self.blocks):
            layer_cache = kv_cache[i] if kv_cache is not None else None
            x, cache = block(x, layer_cache)
            new_kv_cache.append(cache)
        
        # Final layer norm
        x = self.ln_f(x)
        
        # Project to vocabulary
        logits = self.lm_head(x)
        
        return logits, new_kv_cache
    
    def compute_loss(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the language modeling loss.
        
        For causal LM, we predict the next token at each position.
        Input:  [t1, t2, t3, t4]
        Target: [t2, t3, t4, t5]
        
        Args:
            input_ids: Token IDs of shape [batch_size, seq_len]
            labels: Optional target labels (if None, use input_ids shifted by 1)
        
        Returns:
            loss: Cross-entropy loss
            logits: Model predictions
        """
        logits, _ = self(input_ids)
        
        if labels is None:
            # Shift for causal LM
            labels = input_ids
        
        # Shift logits and labels for next-token prediction
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        
        # Compute cross-entropy loss
        loss = F.cross_entropy(
            shift_logits.view(-1, self.config.vocab_size),
            shift_labels.view(-1),
            ignore_index=self.config.pad_token_id,
        )
        
        return loss, logits
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        eos_token_id: Optional[int] = None,
        use_kv_cache: bool = True,
    ) -> torch.Tensor:
        """
        Generate text autoregressively.
        
        Args:
            input_ids: Starting token IDs of shape [batch_size, seq_len]
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: Top-K sampling (0 = disabled)
            top_p: Nucleus sampling threshold
            eos_token_id: Stop generation when this token is generated
            use_kv_cache: Whether to use KV cache for efficiency
        
        Returns:
            Generated token IDs of shape [batch_size, seq_len + num_generated]
        """
        self.eval()
        
        if eos_token_id is None:
            eos_token_id = self.config.eos_token_id
        
        batch_size = input_ids.size(0)
        generated = input_ids
        kv_cache = None
        
        for _ in range(max_new_tokens):
            # Use only the last token if using KV cache
            if use_kv_cache and kv_cache is not None:
                curr_input = generated[:, -1:]
            else:
                # Truncate to max_seq_len if needed
                curr_input = generated[:, -self.config.max_seq_len:]
            
            # Forward pass
            logits, kv_cache = self(curr_input, kv_cache if use_kv_cache else None)
            
            # Get logits for the last position
            next_token_logits = logits[:, -1, :] / temperature
            
            # Apply Top-K filtering
            if top_k > 0:
                top_k_values, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                min_top_k = top_k_values[:, -1].unsqueeze(-1)
                next_token_logits = torch.where(
                    next_token_logits < min_top_k,
                    torch.full_like(next_token_logits, float("-inf")),
                    next_token_logits,
                )
            
            # Apply Top-P (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                # Remove tokens with cumulative probability above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False
                
                for batch_idx in range(batch_size):
                    indices_to_remove = sorted_indices[batch_idx, sorted_indices_to_remove[batch_idx]]
                    next_token_logits[batch_idx, indices_to_remove] = float("-inf")
            
            # Sample from the distribution
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to generated sequence
            generated = torch.cat([generated, next_token], dim=1)
            
            # Check for EOS token
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break
        
        return generated
    
    def save_pretrained(self, save_path: str) -> None:
        """Save model weights and config."""
        os.makedirs(save_path, exist_ok=True)
        
        # Save config
        self.config.save(os.path.join(save_path, "config.yaml"))
        
        # Save model weights
        torch.save(self.state_dict(), os.path.join(save_path, "model.pt"))
    
    @classmethod
    def from_pretrained(cls, load_path: str, device: str = "cpu") -> "TinyLLM":
        """Load model from saved weights."""
        # Load config
        config = TinyLLMConfig.from_yaml(os.path.join(load_path, "config.yaml"))
        
        # Create model
        model = cls(config)
        
        # Load weights
        state_dict = torch.load(
            os.path.join(load_path, "model.pt"),
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        
        return model
