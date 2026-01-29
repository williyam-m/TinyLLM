#!/usr/bin/env python3
"""
tinyllm.py - TinyLLM Chat Interface

Usage:
    python tinyllm.py start [options]
    
Example:
    python tinyllm.py start --model ./checkpoints/final
"""

import argparse
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.model import TinyLLM
from src.tokenizer import Tokenizer
from src.inference import Generator


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="TinyLLM Chat Interface",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Start command
    start_parser = subparsers.add_parser("start", help="Start the chat server")
    
    start_parser.add_argument(
        "--model", "-m",
        type=str,
        default="./checkpoints/final",
        help="Path to model checkpoint directory",
    )
    
    start_parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Device to run inference on",
    )
    
    start_parser.add_argument(
        "--temperature", "-t",
        type=float,
        default=0.8,
        help="Sampling temperature (higher = more random)",
    )
    
    start_parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-K sampling",
    )
    
    start_parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-P (nucleus) sampling",
    )
    
    start_parser.add_argument(
        "--max-tokens",
        type=int,
        default=150,
        help="Maximum tokens to generate per response",
    )
    
    # Generate command (for single generation)
    gen_parser = subparsers.add_parser("generate", help="Generate text from a prompt")
    
    gen_parser.add_argument(
        "prompt",
        type=str,
        help="Input prompt",
    )
    
    gen_parser.add_argument(
        "--model", "-m",
        type=str,
        default="./checkpoints/final",
        help="Path to model checkpoint directory",
    )
    
    gen_parser.add_argument(
        "--max-tokens",
        type=int,
        default=100,
        help="Maximum tokens to generate",
    )
    
    gen_parser.add_argument(
        "--temperature", "-t",
        type=float,
        default=0.8,
        help="Sampling temperature",
    )
    
    return parser.parse_args()


def print_banner():
    """Print the TinyLLM banner."""
    banner = """
╔════════════════════════════════════════════════════════════╗
║                                                            ║
║   ████████╗██╗███╗   ██╗██╗   ██╗██╗     ██╗     ███╗   ███╗║
║   ╚══██╔══╝██║████╗  ██║╚██╗ ██╔╝██║     ██║     ████╗ ████║║
║      ██║   ██║██╔██╗ ██║ ╚████╔╝ ██║     ██║     ██╔████╔██║║
║      ██║   ██║██║╚██╗██║  ╚██╔╝  ██║     ██║     ██║╚██╔╝██║║
║      ██║   ██║██║ ╚████║   ██║   ███████╗███████╗██║ ╚═╝ ██║║
║      ╚═╝   ╚═╝╚═╝  ╚═══╝   ╚═╝   ╚══════╝╚══════╝╚═╝     ╚═╝║
║                                                            ║
║                  A Tiny Language Model                     ║
║                                                            ║
╚════════════════════════════════════════════════════════════╝
"""
    print(banner)


def start_chat(args):
    """Start interactive chat session."""
    print_banner()
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"\n❌ Error: Model not found at '{args.model}'")
        print("\nTo train a model, run:")
        print("  python trainllm.py <your_data.txt>")
        print("\nOr specify a different model path with --model")
        sys.exit(1)
    
    print(f"Loading model from: {args.model}")
    print("Please wait...\n")
    
    # Load tokenizer and model
    try:
        tokenizer = Tokenizer()
        model = TinyLLM.from_pretrained(args.model)
        generator = Generator(model, tokenizer, device=args.device)
        
        print(f"✓ Model loaded successfully!")
        print(f"  Parameters: {model.num_parameters:,}")
        print(f"  Device: {generator.device}")
        print(f"  Temperature: {args.temperature}")
        print(f"  Max tokens: {args.max_tokens}")
        
    except Exception as e:
        print(f"\n❌ Error loading model: {e}")
        sys.exit(1)
    
    # Chat loop
    print("\n" + "="*60)
    print("Chat started! Type your message and press Enter.")
    print("Commands:")
    print("  /quit or /exit - Exit the chat")
    print("  /clear         - Clear conversation history")
    print("  /temp <value>  - Set temperature")
    print("  /help          - Show this help")
    print("="*60 + "\n")
    
    history = ""
    
    while True:
        try:
            # Get user input
            user_input = input("\n🧑 You: ").strip()
            
            # Handle empty input
            if not user_input:
                continue
            
            # Handle commands
            if user_input.startswith("/"):
                command = user_input.lower().split()[0]
                
                if command in ["/quit", "/exit", "/q"]:
                    print("\nGoodbye! 👋")
                    break
                
                elif command == "/clear":
                    history = ""
                    print("✓ Conversation history cleared.")
                    continue
                
                elif command == "/temp":
                    try:
                        new_temp = float(user_input.split()[1])
                        args.temperature = max(0.1, min(2.0, new_temp))
                        print(f"✓ Temperature set to {args.temperature}")
                    except (IndexError, ValueError):
                        print("Usage: /temp <value> (e.g., /temp 0.7)")
                    continue
                
                elif command == "/help":
                    print("Commands:")
                    print("  /quit or /exit - Exit the chat")
                    print("  /clear         - Clear conversation history")
                    print("  /temp <value>  - Set temperature (0.1-2.0)")
                    continue
                
                else:
                    print(f"Unknown command: {command}")
                    continue
            
            # Generate response
            print("\n🤖 TinyLLM: ", end="", flush=True)
            
            # Build prompt
            if history:
                prompt = f"{history}\nUser: {user_input}\nAssistant:"
            else:
                prompt = f"User: {user_input}\nAssistant:"
            
            # Generate
            response = generator.generate(
                prompt=prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                #top_k=args.top_k,
                #top_p=args.top_p,
                stop_sequences=["\nUser:", "\n\n", "\nAssistant:"],
            )
            
            # Extract only the new generated text (remove the input prompt)
            # The response includes the full prompt + generated text
            if len(response) > len(prompt):
                assistant_response = response[len(prompt):].strip()
            else:
                assistant_response = response.strip()
            
            # Clean up: remove any unwanted trailing patterns
            for stop_token in ["\nUser:", "\nAssistant:", "User:", "Assistant:"]:
                if stop_token in assistant_response:
                    assistant_response = assistant_response.split(stop_token)[0].strip()
            
            # Handle empty response
            if not assistant_response:
                assistant_response = "(No response generated)"
            
            print(assistant_response)
            
            # Update history (keep the clean conversation)
            history = f"{history}\nUser: {user_input}\nAssistant: {assistant_response}".strip()
            
            # Limit history length
            if len(history) > 2000:
                # Keep only recent conversation
                lines = history.split("\n")
                history = "\n".join(lines[-20:])
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            continue


def generate_text(args):
    """Generate text from a prompt (non-interactive)."""
    if not os.path.exists(args.model):
        print(f"Error: Model not found at '{args.model}'")
        sys.exit(1)
    
    # Load model
    tokenizer = Tokenizer()
    model = TinyLLM.from_pretrained(args.model)
    generator = Generator(model, tokenizer)
    
    # Generate
    output = generator.generate(
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    
    print(output)


def main():
    """Main entry point."""
    args = parse_args()
    
    if args.command == "start":
        start_chat(args)
    elif args.command == "generate":
        generate_text(args)
    else:
        # Default to start if no command given
        print("Usage: python tinyllm.py <command>")
        print("\nCommands:")
        print("  start    - Start interactive chat")
        print("  generate - Generate text from a prompt")
        print("\nExample:")
        print("  python tinyllm.py start --model ./checkpoints/final")
        print("  python tinyllm.py generate 'Once upon a time'")


if __name__ == "__main__":
    main()
