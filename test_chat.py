#!/usr/bin/env python3
"""Quick test script for chat generation."""

import sys
sys.path.insert(0, "src")

from src.model import TinyLLM
from src.tokenizer import Tokenizer  
from src.inference import Generator

def main():
    tokenizer = Tokenizer()
    model = TinyLLM.from_pretrained('./checkpoints/final')
    generator = Generator(model, tokenizer)

    prompt = 'User: Hello!\nAssistant:'
    print(f'Prompt length: {len(prompt)}')
    print(f'Prompt: {repr(prompt)}')
    print()
    
    response = generator.generate(
        prompt=prompt, 
        max_new_tokens=50, 
        temperature=0.8,
        stop_sequences=["User:", "\n\n"]
    )
    
    print(f'Response length: {len(response)}')
    print(f'Response: {repr(response)}')
    print()
    
    # Extract the assistant response
    if len(response) > len(prompt):
        extracted = response[len(prompt):].strip()
    else:
        extracted = "(No response generated)"
    
    print(f'Extracted: {repr(extracted)}')

if __name__ == "__main__":
    main()
