"""
Tokenizer for TinyLLM

Uses tiktoken (GPT-2 tokenizer) for efficient BPE tokenization.
"""

import tiktoken
from typing import List, Union


class Tokenizer:
    """
    Tokenizer wrapper using tiktoken (GPT-2 encoding).
    
    Uses the same tokenizer as GPT-2/3 for compatibility.
    """
    
    def __init__(self, encoding_name: str = "gpt2"):
        """
        Initialize tokenizer.
        
        Args:
            encoding_name: Name of the tiktoken encoding to use
        """
        self.encoding = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self.encoding.n_vocab
        
        # Special tokens
        self.eos_token = "<|endoftext|>"
        self.eos_token_id = self.encoding.encode(self.eos_token, allowed_special={self.eos_token})[0]
        self.pad_token_id = self.eos_token_id  # Use EOS as PAD
    
    def encode(
        self,
        text: str,
        add_eos: bool = False,
    ) -> List[int]:
        """
        Encode text to token IDs.
        
        Args:
            text: Text string to encode
            add_eos: Whether to add EOS token at the end
        
        Returns:
            List of token IDs
        """
        tokens = self.encoding.encode(text, allowed_special={self.eos_token})
        
        if add_eos:
            tokens.append(self.eos_token_id)
        
        return tokens
    
    def decode(
        self,
        token_ids: Union[List[int], "torch.Tensor"],
        skip_special_tokens: bool = False,
    ) -> str:
        """
        Decode token IDs to text.
        
        Args:
            token_ids: List or tensor of token IDs
            skip_special_tokens: Whether to skip special tokens
        
        Returns:
            Decoded text string
        """
        # Convert tensor to list if needed
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        
        # Filter out special tokens if requested
        if skip_special_tokens:
            token_ids = [t for t in token_ids if t != self.eos_token_id]
        
        return self.encoding.decode(token_ids)
    
    def __len__(self) -> int:
        """Return vocabulary size."""
        return self.vocab_size
    
    def __call__(self, text: str, **kwargs) -> List[int]:
        """Shorthand for encode."""
        return self.encode(text, **kwargs)
