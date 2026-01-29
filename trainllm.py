#!/usr/bin/env python3
"""
trainllm.py - Training script for TinyLLM

Usage:
    python trainllm.py <data_file> [options]
    
Example:
    python trainllm.py data.txt --epochs 5 --batch-size 16
"""

import argparse
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.model import TinyLLM, TinyLLMConfig
from src.tokenizer import Tokenizer
from src.data import TextDataset
from src.training import Trainer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train TinyLLM on a text file",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    parser.add_argument(
        "data_file",
        type=str,
        help="Path to the training text file",
    )
    
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="./checkpoints",
        help="Directory to save model checkpoints",
    )
    
    parser.add_argument(
        "--model-size", "-m",
        type=str,
        choices=["tiny", "small", "medium"],
        default="small",
        help="Model size configuration",
    )
    
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        default=3,
        help="Number of training epochs",
    )
    
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=8,
        help="Training batch size",
    )
    
    parser.add_argument(
        "--learning-rate", "-lr",
        type=float,
        default=3e-4,
        help="Learning rate",
    )
    
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=256,
        help="Maximum sequence length",
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Device to train on",
    )
    
    parser.add_argument(
        "--gradient-accumulation",
        type=int,
        default=4,
        help="Gradient accumulation steps",
    )
    
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    # Validate input file
    if not os.path.exists(args.data_file):
        print(f"Error: Data file not found: {args.data_file}")
        sys.exit(1)
    
    # Print banner
    print("\n" + "="*60)
    print("  TinyLLM Training")
    print("="*60)
    print(f"  Data file: {args.data_file}")
    print(f"  Model size: {args.model_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Max sequence length: {args.max_seq_len}")
    print(f"  Output directory: {args.output_dir}")
    print("="*60 + "\n")
    
    # Create tokenizer
    print("Loading tokenizer...")
    tokenizer = Tokenizer()
    print(f"Vocabulary size: {tokenizer.vocab_size:,}")
    
    # Create or load model
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        model = TinyLLM.from_pretrained(args.resume)
    else:
        # Create model config based on size
        if args.model_size == "tiny":
            config = TinyLLMConfig.tiny()
        elif args.model_size == "medium":
            config = TinyLLMConfig.medium()
        else:
            config = TinyLLMConfig.small()
        
        # Override max_seq_len
        config.max_seq_len = args.max_seq_len
        
        print(f"Creating TinyLLM model ({args.model_size})...")
        model = TinyLLM(config)
    
    print(f"Model parameters: {model.num_parameters:,}")
    
    # Create dataset
    print(f"\nLoading dataset from: {args.data_file}")
    dataset = TextDataset(
        file_path=args.data_file,
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
    )
    print(f"Training samples: {len(dataset):,}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_dataset=dataset,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.epochs,
        gradient_accumulation_steps=args.gradient_accumulation,
        save_dir=args.output_dir,
        device=args.device,
    )
    
    # Train
    trainer.train()
    
    print(f"\nTraining complete! Model saved to: {args.output_dir}")
    print("You can now start the chat server with: python tinyllm.py start")


if __name__ == "__main__":
    main()
