"""
Dataset classes for TinyLLM training.
"""

import torch
from torch.utils.data import Dataset
from typing import List, Optional
import os


class TextDataset(Dataset):
    """
    Simple text dataset for language model training.
    
    Loads a text file and creates training examples by chunking
    into sequences of max_seq_len tokens.
    """
    
    def __init__(
        self,
        file_path: str,
        tokenizer,
        max_seq_len: int,
        stride: Optional[int] = None,
    ):
        """
        Initialize dataset.
        
        Args:
            file_path: Path to the text file
            tokenizer: Tokenizer instance
            max_seq_len: Maximum sequence length
            stride: Stride for sliding window (default: max_seq_len // 2)
        """
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.stride = stride if stride is not None else max(1, max_seq_len // 2)
        
        # Load and tokenize the text
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        
        # Tokenize the entire text
        self.tokens = tokenizer.encode(text, add_eos=True)
        
        # Create training examples with sliding window
        # Each example has max_seq_len tokens (input is [:-1], target is [1:])
        self.examples = []
        for i in range(0, max(1, len(self.tokens) - max_seq_len), self.stride):
            example = self.tokens[i : i + max_seq_len]
            # Pad if necessary
            if len(example) < max_seq_len:
                example = example + [tokenizer.pad_token_id] * (max_seq_len - len(example))
            self.examples.append(example)
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """
        Get a training example.
        
        Returns a tensor of tokens of length max_seq_len.
        """
        return torch.tensor(self.examples[idx], dtype=torch.long)


class ChatDataset(Dataset):
    """
    Dataset for instruction/chat format data.
    
    Expects data in format:
    User: <message>
    Assistant: <response>
    """
    
    def __init__(
        self,
        file_path: str,
        tokenizer,
        max_seq_len: int,
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        
        # Load conversations
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        
        # Split into conversations (separated by double newline)
        conversations = text.strip().split("\n\n")
        
        # Tokenize each conversation
        self.examples = []
        for conv in conversations:
            tokens = tokenizer.encode(conv.strip(), add_eos=True)
            if len(tokens) <= max_seq_len:
                # Pad to max_seq_len
                tokens = tokens + [tokenizer.pad_token_id] * (max_seq_len + 1 - len(tokens))
                self.examples.append(tokens[:max_seq_len + 1])
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.tensor(self.examples[idx], dtype=torch.long)


def collate_fn(batch: List[torch.Tensor]) -> torch.Tensor:
    """
    Collate function for DataLoader.
    
    Simply stacks the batch tensors.
    """
    return torch.stack(batch, dim=0)
