"""
Text Generation for TinyLLM.

Provides utilities for generating text from a trained model.
"""

import torch
from typing import Optional, List

from ..model import TinyLLM
from ..tokenizer import Tokenizer


class Generator:
    """
    Text generator for TinyLLM.
    
    Wraps the model generation with tokenization and decoding.
    """
    
    def __init__(
        self,
        model: TinyLLM,
        tokenizer: Tokenizer,
        device: str = "auto",
    ):
        """
        Initialize generator.
        
        Args:
            model: Trained TinyLLM model
            tokenizer: Tokenizer instance
            device: Device to run inference on
        """
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            self.device = device
        
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer
    
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        stop_sequences: Optional[List[str]] = None,
    ) -> str:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input text prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-K sampling
            top_p: Nucleus sampling threshold
            stop_sequences: List of sequences to stop generation at
        
        Returns:
            Generated text (including the prompt)
        """
        # Tokenize prompt
        input_ids = self.tokenizer.encode(prompt)
        input_ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        
        # Generate
        output_ids = self.model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        
        # Decode
        generated_text = self.tokenizer.decode(output_ids[0])
        
        # Handle stop sequences - only apply to newly generated text, not the prompt
        if stop_sequences:
            # Find where generation starts (after the prompt)
            prompt_len = len(prompt)
            generated_part = generated_text[prompt_len:]
            
            for stop_seq in stop_sequences:
                if stop_seq in generated_part:
                    # Find first occurrence in generated part and truncate
                    stop_idx = generated_part.find(stop_seq)
                    generated_text = generated_text[:prompt_len + stop_idx]
                    break
        
        return generated_text
    
    def chat(
        self,
        user_input: str,
        history: Optional[str] = None,
        system_prompt: str = "You are a helpful AI assistant.",
        max_new_tokens: int = 150,
        temperature: float = 0.8,
    ) -> str:
        """
        Generate a chat response.
        
        Args:
            user_input: User's message
            history: Previous conversation history
            system_prompt: System instruction
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
        
        Returns:
            Assistant's response
        """
        # Build prompt
        if history:
            prompt = f"{history}\nUser: {user_input}\nAssistant:"
        else:
            prompt = f"{system_prompt}\n\nUser: {user_input}\nAssistant:"
        
        # Generate
        response = self.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop_sequences=["User:", "\n\n"],
        )
        
        # Extract assistant response
        if "Assistant:" in response:
            response = response.split("Assistant:")[-1].strip()
        
        return response
