"""
Training module for TinyLLM.

Implements the training loop with:
- Mixed precision training
- Gradient accumulation
- Learning rate scheduling
- Checkpointing
- Logging
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import os
import time
import math
from typing import Optional, Dict, Any
from tqdm import tqdm

from ..model import TinyLLM, TinyLLMConfig
from ..tokenizer import Tokenizer
from ..data import TextDataset, collate_fn


class Trainer:
    """
    Trainer class for TinyLLM.
    
    Handles the complete training pipeline including:
    - Data loading
    - Optimization
    - Checkpointing
    - Logging
    """
    
    def __init__(
        self,
        model: TinyLLM,
        train_dataset: TextDataset,
        val_dataset: Optional[TextDataset] = None,
        # Training hyperparameters
        batch_size: int = 8,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.1,
        num_epochs: int = 3,
        warmup_steps: int = 100,
        max_grad_norm: float = 1.0,
        # Gradient accumulation
        gradient_accumulation_steps: int = 1,
        # Checkpointing
        save_dir: str = "./checkpoints",
        save_every: int = 1000,
        # Logging
        log_every: int = 10,
        # Device
        device: str = "auto",
    ):
        # Set device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            self.device = device
        
        # Model
        self.model = model.to(self.device)
        
        # Datasets and dataloaders
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0,
            pin_memory=True if self.device == "cuda" else False,
        )
        
        if val_dataset is not None:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=0,
            )
        else:
            self.val_loader = None
        
        # Hyperparameters
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.num_epochs = num_epochs
        self.warmup_steps = warmup_steps
        self.max_grad_norm = max_grad_norm
        self.gradient_accumulation_steps = gradient_accumulation_steps
        
        # Optimizer
        self.optimizer = self._create_optimizer()
        
        # Scheduler
        total_steps = len(self.train_loader) * num_epochs // gradient_accumulation_steps
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=learning_rate * 0.1,
        )
        
        # Checkpointing
        self.save_dir = save_dir
        self.save_every = save_every
        os.makedirs(save_dir, exist_ok=True)
        
        # Logging
        self.log_every = log_every
        
        # Training state
        self.global_step = 0
        self.best_val_loss = float("inf")
    
    def _create_optimizer(self) -> AdamW:
        """Create AdamW optimizer with weight decay."""
        # Separate parameters that should and shouldn't have weight decay
        decay_params = []
        no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "bias" in name or "ln" in name or "LayerNorm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        
        param_groups = [
            {"params": decay_params, "weight_decay": self.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        
        return AdamW(param_groups, lr=self.learning_rate, betas=(0.9, 0.95), eps=1e-8)
    
    def _get_lr(self) -> float:
        """Get current learning rate with warmup."""
        if self.global_step < self.warmup_steps:
            return self.learning_rate * (self.global_step + 1) / self.warmup_steps
        return self.scheduler.get_last_lr()[0]
    
    def train(self) -> Dict[str, Any]:
        """
        Run the training loop.
        
        Returns:
            Dictionary with training statistics
        """
        print(f"\n{'='*60}")
        print(f"Training TinyLLM")
        print(f"{'='*60}")
        print(f"Model parameters: {self.model.num_parameters:,}")
        print(f"Device: {self.device}")
        print(f"Training samples: {len(self.train_dataset):,}")
        print(f"Batch size: {self.batch_size}")
        print(f"Gradient accumulation: {self.gradient_accumulation_steps}")
        print(f"Effective batch size: {self.batch_size * self.gradient_accumulation_steps}")
        print(f"Epochs: {self.num_epochs}")
        print(f"{'='*60}\n")
        
        self.model.train()
        total_loss = 0.0
        log_loss = 0.0
        start_time = time.time()
        
        for epoch in range(self.num_epochs):
            epoch_loss = 0.0
            num_batches = 0
            
            progress_bar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch + 1}/{self.num_epochs}",
                leave=True,
            )
            
            for batch_idx, batch in enumerate(progress_bar):
                # Move to device
                input_ids = batch.to(self.device)
                
                # Forward pass
                loss, _ = self.model.compute_loss(input_ids)
                
                # Check for NaN
                if torch.isnan(loss):
                    print(f"\nWarning: NaN loss detected, skipping batch")
                    self.optimizer.zero_grad()
                    continue
                
                loss = loss / self.gradient_accumulation_steps
                
                # Backward pass
                loss.backward()
                
                # Accumulate loss for logging
                total_loss += loss.item() * self.gradient_accumulation_steps
                log_loss += loss.item() * self.gradient_accumulation_steps
                epoch_loss += loss.item() * self.gradient_accumulation_steps
                num_batches += 1
                
                # Gradient accumulation step
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    
                    # Optimizer step
                    # Apply warmup
                    if self.global_step < self.warmup_steps:
                        lr_scale = (self.global_step + 1) / self.warmup_steps
                        for pg in self.optimizer.param_groups:
                            pg["lr"] = self.learning_rate * lr_scale
                    
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    
                    self.global_step += 1
                    
                    # Logging
                    if self.global_step % self.log_every == 0:
                        avg_loss = log_loss / self.log_every
                        perplexity = math.exp(min(avg_loss, 20))  # Clamp to prevent overflow
                        lr = self._get_lr()
                        
                        progress_bar.set_postfix({
                            "loss": f"{avg_loss:.4f}",
                            "ppl": f"{perplexity:.2f}",
                            "lr": f"{lr:.2e}",
                        })
                        
                        log_loss = 0.0
                    
                    # Checkpointing
                    if self.global_step % self.save_every == 0:
                        self._save_checkpoint(f"step_{self.global_step}")
            
            # End of epoch
            avg_epoch_loss = epoch_loss / num_batches
            print(f"\nEpoch {epoch + 1} completed. Average loss: {avg_epoch_loss:.4f}")
            
            # Validation
            if self.val_loader is not None:
                val_loss = self.evaluate()
                print(f"Validation loss: {val_loss:.4f}, Perplexity: {math.exp(val_loss):.2f}")
                
                # Save best model
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self._save_checkpoint("best")
                    print("New best model saved!")
        
        # Training complete
        total_time = time.time() - start_time
        avg_loss = total_loss / (len(self.train_loader) * self.num_epochs)
        
        # Save final model
        self._save_checkpoint("final")
        
        print(f"\n{'='*60}")
        print(f"Training complete!")
        print(f"Total time: {total_time / 60:.2f} minutes")
        print(f"Final average loss: {avg_loss:.4f}")
        print(f"Model saved to: {self.save_dir}")
        print(f"{'='*60}\n")
        
        return {
            "total_loss": total_loss,
            "avg_loss": avg_loss,
            "total_time": total_time,
            "global_step": self.global_step,
        }
    
    @torch.no_grad()
    def evaluate(self) -> float:
        """
        Evaluate the model on validation set.
        
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        for batch in self.val_loader:
            input_ids = batch.to(self.device)
            loss, _ = self.model.compute_loss(input_ids)
            total_loss += loss.item()
            num_batches += 1
        
        self.model.train()
        return total_loss / num_batches
    
    def _save_checkpoint(self, name: str) -> None:
        """Save a checkpoint."""
        checkpoint_path = os.path.join(self.save_dir, name)
        self.model.save_pretrained(checkpoint_path)


def train_model(
    data_path: str,
    output_dir: str = "./checkpoints",
    model_size: str = "small",
    batch_size: int = 8,
    learning_rate: float = 3e-4,
    num_epochs: int = 3,
    max_seq_len: int = 256,
    device: str = "auto",
) -> TinyLLM:
    """
    Train a TinyLLM model from a text file.
    
    Args:
        data_path: Path to training text file
        output_dir: Directory to save checkpoints
        model_size: Model size ("tiny", "small", "medium")
        batch_size: Training batch size
        learning_rate: Learning rate
        num_epochs: Number of training epochs
        max_seq_len: Maximum sequence length
        device: Device to train on
    
    Returns:
        Trained TinyLLM model
    """
    # Create tokenizer
    tokenizer = Tokenizer()
    
    # Create model config
    if model_size == "tiny":
        config = TinyLLMConfig.tiny()
    elif model_size == "medium":
        config = TinyLLMConfig.medium()
    else:
        config = TinyLLMConfig.small()
    
    # Override max_seq_len
    config.max_seq_len = max_seq_len
    
    # Create model
    model = TinyLLM(config)
    
    # Create dataset
    dataset = TextDataset(
        file_path=data_path,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_dataset=dataset,
        batch_size=batch_size,
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        save_dir=output_dir,
        device=device,
    )
    
    # Train
    trainer.train()
    
    return model
