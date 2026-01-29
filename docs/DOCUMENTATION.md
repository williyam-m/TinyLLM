# TinyLLM: Complete Technical Documentation

> A deep dive into building a Large Language Model from scratch

---

## 📚 Table of Contents

1. [Introduction](#introduction)
2. [What is a Large Language Model?](#what-is-a-large-language-model)
3. [TinyLLM vs Modern LLMs](#tinyllm-vs-modern-llms)
4. [Architecture Deep Dive](#architecture-deep-dive)
5. [Key Concepts & Terminology](#key-concepts--terminology)
6. [Code Walkthrough](#code-walkthrough)
7. [Training Process](#training-process)
8. [Inference & Generation](#inference--generation)
9. [Scaling Laws](#scaling-laws)
10. [References](#references)

---

## Introduction

TinyLLM is an educational implementation of a **decoder-only transformer** language model, following the same architecture as GPT-2, GPT-3, GPT-4, and Claude. This documentation explains every component in detail, comparing it to production LLMs.

### Why Build From Scratch?

Understanding LLMs requires knowing:
- How text becomes numbers (tokenization)
- How the model "understands" context (attention)
- How it generates new text (autoregressive decoding)
- How training shapes its behavior (loss functions, optimization)

---

## What is a Large Language Model?

A **Large Language Model (LLM)** is a neural network trained to predict the next word (token) in a sequence. Despite this simple objective, LLMs learn:

- Grammar and syntax
- Facts and knowledge
- Reasoning patterns
- Writing styles

### The Core Idea: Next Token Prediction

```
Input:  "The capital of France is"
Output: "Paris" (with high probability)
```

The model assigns probabilities to every word in its vocabulary and picks the most likely one (or samples from the distribution).

### Comparison: TinyLLM vs Production LLMs

| Aspect | TinyLLM | GPT-4 | Claude 3 |
|--------|---------|-------|----------|
| **Parameters** | 1-45 Million | ~1.7 Trillion | Undisclosed (estimated 100B+) |
| **Training Data** | User's text files | Trillions of tokens | Trillions of tokens |
| **Context Length** | 128-512 tokens | 128K tokens | 200K tokens |
| **Architecture** | Decoder-only Transformer | Decoder-only Transformer (MoE) | Decoder-only Transformer |
| **Training Time** | Minutes | Months | Months |
| **Training Cost** | $0 | $100M+ | $100M+ |

Despite the massive difference in scale, **the fundamental architecture is the same**. TinyLLM uses the exact same building blocks as ChatGPT and Claude.

---

## TinyLLM vs Modern LLMs

### Architectural Similarities

TinyLLM implements all core components found in GPT and Claude:

| Component | TinyLLM | GPT-2/3 | GPT-4 | Claude |
|-----------|---------|---------|-------|--------|
| Token Embeddings | ✅ | ✅ | ✅ | ✅ |
| Positional Embeddings | ✅ (Learned) | ✅ (Learned) | ✅ (RoPE) | ✅ (RoPE) |
| Multi-Head Attention | ✅ | ✅ | ✅ (GQA) | ✅ (GQA) |
| Causal Masking | ✅ | ✅ | ✅ | ✅ |
| Feed-Forward Network | ✅ (GELU) | ✅ (GELU) | ✅ (SwiGLU) | ✅ (SwiGLU) |
| Layer Normalization | ✅ (Pre-Norm) | ✅ (Pre-Norm) | ✅ (RMSNorm) | ✅ (RMSNorm) |
| Residual Connections | ✅ | ✅ | ✅ | ✅ |
| Weight Tying | ✅ | ✅ | ? | ? |
| KV-Cache | ✅ | ✅ | ✅ | ✅ |

### What Modern LLMs Add

1. **Mixture of Experts (MoE)**: GPT-4 uses multiple "expert" FFN networks, routing tokens to different experts
2. **Grouped Query Attention (GQA)**: Shares key-value heads across query heads for efficiency
3. **RoPE Positional Embeddings**: Rotary embeddings that scale better to long contexts
4. **RMSNorm**: Simpler, faster normalization
5. **SwiGLU Activation**: More expressive FFN activation function
6. **Flash Attention**: Memory-efficient attention computation
7. **RLHF/Constitutional AI**: Post-training alignment

---

## Architecture Deep Dive

### The Complete Data Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         TinyLLM ARCHITECTURE                            │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   "Hello world" ─────────────────────────────────────────────────────   │
│         │                                                               │
│         ▼                                                               │
│   ┌─────────────┐                                                       │
│   │  TOKENIZER  │  Converts text to numbers (token IDs)                │
│   │  (tiktoken) │  "Hello world" → [15496, 995]                        │
│   └──────┬──────┘                                                       │
│          │                                                              │
│          ▼                                                              │
│   ┌─────────────────────────────────────────────────────────────────┐  │
│   │                    TOKEN EMBEDDING                               │  │
│   │  Lookup table: token_id → 256-dimensional vector                │  │
│   │  [15496, 995] → [[0.1, -0.3, ...], [0.5, 0.2, ...]]            │  │
│   │  Shape: [batch_size, seq_len, d_model]                          │  │
│   └──────────────────────────────────────────────────────────────────┘  │
│          │                                                              │
│          ▼                                                              │
│   ┌─────────────────────────────────────────────────────────────────┐  │
│   │                 POSITIONAL EMBEDDING                             │  │
│   │  Adds position information (token 1, token 2, ...)              │  │
│   │  Position 0 → [0.01, 0.02, ...]                                 │  │
│   │  Position 1 → [0.03, -0.01, ...]                                │  │
│   │  Final = Token_Embedding + Positional_Embedding                 │  │
│   └──────────────────────────────────────────────────────────────────┘  │
│          │                                                              │
│          ▼                                                              │
│   ┌─────────────────────────────────────────────────────────────────┐  │
│   │                    DROPOUT (10%)                                 │  │
│   │  Randomly zeros elements during training for regularization     │  │
│   └──────────────────────────────────────────────────────────────────┘  │
│          │                                                              │
│          ▼                                                              │
│   ╔═════════════════════════════════════════════════════════════════╗  │
│   ║             TRANSFORMER DECODER BLOCK × N layers                 ║  │
│   ╠═════════════════════════════════════════════════════════════════╣  │
│   ║                                                                  ║  │
│   ║   ┌─────────────┐                                               ║  │
│   ║   │ Layer Norm 1│  Normalize before attention                   ║  │
│   ║   └──────┬──────┘                                               ║  │
│   ║          │                                                       ║  │
│   ║          ▼                                                       ║  │
│   ║   ┌─────────────────────────────────────────────────────────┐   ║  │
│   ║   │          MULTI-HEAD CAUSAL SELF-ATTENTION               │   ║  │
│   ║   │                                                          │   ║  │
│   ║   │  Q = X @ Wq   (What am I looking for?)                  │   ║  │
│   ║   │  K = X @ Wk   (What do I contain?)                      │   ║  │
│   ║   │  V = X @ Wv   (What information do I have?)             │   ║  │
│   ║   │                                                          │   ║  │
│   ║   │  Attention = softmax(Q @ K^T / √d_k) @ V                │   ║  │
│   ║   │                                                          │   ║  │
│   ║   │  Causal Mask: Can only attend to previous tokens        │   ║  │
│   ║   └─────────────────────────────────────────────────────────┘   ║  │
│   ║          │                                                       ║  │
│   ║          ▼                                                       ║  │
│   ║   ┌─────────────┐                                               ║  │
│   ║   │  + Residual │  Add original input back                      ║  │
│   ║   └──────┬──────┘                                               ║  │
│   ║          │                                                       ║  │
│   ║          ▼                                                       ║  │
│   ║   ┌─────────────┐                                               ║  │
│   ║   │ Layer Norm 2│  Normalize before FFN                         ║  │
│   ║   └──────┬──────┘                                               ║  │
│   ║          │                                                       ║  │
│   ║          ▼                                                       ║  │
│   ║   ┌─────────────────────────────────────────────────────────┐   ║  │
│   ║   │            FEED-FORWARD NETWORK (MLP)                    │   ║  │
│   ║   │                                                          │   ║  │
│   ║   │  x → Linear(d_model → 4*d_model)                        │   ║  │
│   ║   │    → GELU activation                                     │   ║  │
│   ║   │    → Linear(4*d_model → d_model)                        │   ║  │
│   ║   │    → Dropout                                             │   ║  │
│   ║   └─────────────────────────────────────────────────────────┘   ║  │
│   ║          │                                                       ║  │
│   ║          ▼                                                       ║  │
│   ║   ┌─────────────┐                                               ║  │
│   ║   │  + Residual │  Add pre-FFN input back                       ║  │
│   ║   └──────┬──────┘                                               ║  │
│   ║          │                                                       ║  │
│   ╚══════════╪══════════════════════════════════════════════════════╝  │
│              │                                                          │
│              ▼  (Repeat for N layers)                                   │
│   ┌─────────────────────────────────────────────────────────────────┐  │
│   │                    FINAL LAYER NORM                              │  │
│   └──────────────────────────────────────────────────────────────────┘  │
│              │                                                          │
│              ▼                                                          │
│   ┌─────────────────────────────────────────────────────────────────┐  │
│   │                      LM HEAD                                     │  │
│   │  Linear projection: d_model → vocab_size (50,257)               │  │
│   │  Produces logits (unnormalized probabilities) for each token    │  │
│   └──────────────────────────────────────────────────────────────────┘  │
│              │                                                          │
│              ▼                                                          │
│   ┌─────────────────────────────────────────────────────────────────┐  │
│   │                      SOFTMAX                                     │  │
│   │  Converts logits to probabilities: P(next_token | context)      │  │
│   │  [2.1, 0.3, -1.2, ...] → [0.45, 0.08, 0.02, ...]               │  │
│   └──────────────────────────────────────────────────────────────────┘  │
│              │                                                          │
│              ▼                                                          │
│         SAMPLE or ARGMAX → Next Token                                   │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Key Concepts & Terminology

### Model Parameters

**Parameters** are the learnable weights in a neural network. They are the "knowledge" of the model.

| Term | Description | TinyLLM Value | GPT-3 Value |
|------|-------------|---------------|-------------|
| **`vocab_size`** | Number of unique tokens the model knows | 50,257 | 50,257 |
| **`d_model`** | Dimension of hidden representations | 256 | 12,288 |
| **`n_layers`** | Number of transformer blocks stacked | 6 | 96 |
| **`n_heads`** | Number of attention heads per layer | 8 | 96 |
| **`d_ff`** | Hidden dimension of FFN (usually 4×d_model) | 1,024 | 49,152 |
| **`max_seq_len`** | Maximum context window (tokens) | 256 | 2,048 |
| **`head_dim`** | Dimension per attention head (d_model/n_heads) | 32 | 128 |

### Calculating Total Parameters

```python
# Token embeddings
token_embed = vocab_size × d_model           # 50,257 × 256 = 12,865,792

# Position embeddings  
pos_embed = max_seq_len × d_model            # 256 × 256 = 65,536

# Per transformer block:
attention_qkv = 3 × d_model × d_model        # 3 × 256 × 256 = 196,608
attention_out = d_model × d_model            # 256 × 256 = 65,536
ffn = 2 × d_model × d_ff                     # 2 × 256 × 1024 = 524,288
layer_norms = 4 × d_model                    # 4 × 256 = 1,024 (negligible)

per_block = 196,608 + 65,536 + 524,288 = 786,432
all_blocks = n_layers × per_block            # 6 × 786,432 = 4,718,592

# Final layer norm + LM head (weight-tied, so not counted)
final_ln = d_model                           # 256

# Total (approximately)
total ≈ 12,865,792 + 65,536 + 4,718,592 = ~17.6 Million
```

### Attention Explained

**Self-Attention** allows each token to "look at" all other tokens and decide which are relevant.

```
Sentence: "The cat sat on the mat because it was tired"

When processing "it", attention helps determine:
- "it" refers to "cat" (high attention weight)
- Not "mat" (lower attention weight)
```

#### Query, Key, Value (Q, K, V)

Think of attention like a search engine:

| Component | Analogy | Purpose |
|-----------|---------|---------|
| **Query (Q)** | Search query | "What information am I looking for?" |
| **Key (K)** | Document titles | "What information does each token offer?" |
| **Value (V)** | Document content | "What is the actual information?" |

```python
# Attention formula
Attention(Q, K, V) = softmax(Q @ K^T / √d_k) @ V

# Where:
# Q @ K^T = similarity scores between query and all keys
# √d_k = scaling factor to prevent softmax from becoming too peaked
# softmax = converts scores to probabilities (sum to 1)
# @ V = weighted sum of values based on attention probabilities
```

#### Multi-Head Attention

Instead of one attention "perspective", use multiple heads to capture different relationships:

```
Head 1: Focuses on syntactic relationships (subject-verb)
Head 2: Focuses on semantic similarity
Head 3: Focuses on positional relationships
...
```

Each head has its own Q, K, V projections. Outputs are concatenated and projected back.

```python
# Multi-head attention
heads = [Attention(Q_i, K_i, V_i) for i in range(n_heads)]
output = Concat(heads) @ W_out
```

#### Causal Masking

In **decoder-only** models (GPT, Claude, TinyLLM), tokens can only attend to previous tokens, not future ones. This is essential for autoregressive generation.

```
Token positions:  [0]   [1]   [2]   [3]   [4]
Tokens:          "The" "cat" "sat" "on" "the"

When processing "sat" (position 2):
- Can see: "The" (0), "cat" (1), "sat" (2) ✓
- Cannot see: "on" (3), "the" (4) ✗

Causal Mask (lower triangular):
     0    1    2    3    4
0  [  1,   0,   0,   0,   0 ]  ← "The" sees only itself
1  [  1,   1,   0,   0,   0 ]  ← "cat" sees "The" and itself
2  [  1,   1,   1,   0,   0 ]  ← "sat" sees first 3 tokens
3  [  1,   1,   1,   1,   0 ]  
4  [  1,   1,   1,   1,   1 ]  ← "the" sees all previous tokens
```

### Feed-Forward Network (FFN)

The FFN adds non-linearity and increases the model's representational capacity:

```python
def FFN(x):
    # Expand to 4x dimension
    hidden = Linear(x, d_model → 4*d_model)
    
    # Non-linear activation (GELU)
    hidden = GELU(hidden)
    
    # Project back down
    output = Linear(hidden, 4*d_model → d_model)
    
    return output
```

**GELU (Gaussian Error Linear Unit)**:
- Smoother than ReLU
- Allows small negative values
- Used in GPT-2, GPT-3, BERT

```python
GELU(x) = x × Φ(x)  # Where Φ is the Gaussian CDF
# Approximation: 0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))
```

### Layer Normalization

Normalizes activations to have zero mean and unit variance, stabilizing training:

```python
def LayerNorm(x):
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True)
    return (x - mean) / (std + epsilon) × gamma + beta
```

**Pre-Norm vs Post-Norm**:

| Style | Formula | Used By |
|-------|---------|---------|
| Post-Norm (Original) | x + Attention(LayerNorm(x)) ❌ | Original Transformer |
| Pre-Norm | x + Attention(LayerNorm(x)) ✓ | GPT-2/3, TinyLLM |

Pre-Norm is more stable for deep networks (many layers).

### Residual Connections

Add the input to the output of each sub-layer:

```python
x = x + Attention(LayerNorm(x))  # Residual around attention
x = x + FFN(LayerNorm(x))        # Residual around FFN
```

**Why?**
- Allows gradients to flow directly through the network
- Helps train very deep networks (100+ layers)
- Each layer can focus on learning "refinements"

### Dropout

Randomly sets elements to zero during training:

```python
Dropout(x, p=0.1)  # 10% of elements become 0
```

**Purpose**: Prevents overfitting by forcing the network to be robust to missing information.

### Weight Tying

The token embedding matrix and the LM head (output projection) share weights:

```python
# Instead of two separate matrices:
embed_weights: [vocab_size, d_model]      # 50,257 × 256
lm_head_weights: [d_model, vocab_size]    # 256 × 50,257

# We share them:
lm_head.weight = embed.weight.T  # Transposed
```

**Benefits**:
- Reduces parameters by ~50,257 × 256 = 12.8M
- Ensures consistency: similar tokens have similar embeddings and predictions

---

## Code Walkthrough

### 1. Configuration (`src/model/config.py`)

Defines all model hyperparameters in a clean dataclass:

```python
@dataclass
class TinyLLMConfig:
    vocab_size: int = 50257      # Number of tokens (GPT-2 vocabulary)
    max_seq_len: int = 256       # Context window size
    d_model: int = 256           # Hidden dimension
    n_layers: int = 6            # Number of transformer blocks
    n_heads: int = 8             # Attention heads
    d_ff: int = 1024             # FFN hidden dimension
    dropout: float = 0.1         # Dropout rate
```

**Why a Config Class?**
- Single source of truth for all hyperparameters
- Easy to save/load model configurations
- Preset configurations (tiny, small, medium)

### 2. Tokenizer (`src/tokenizer/tokenizer.py`)

Converts text to token IDs using tiktoken (GPT-2's tokenizer):

```python
class Tokenizer:
    def __init__(self):
        self.encoding = tiktoken.get_encoding("gpt2")
    
    def encode(self, text: str) -> List[int]:
        return self.encoding.encode(text)
    
    def decode(self, token_ids: List[int]) -> str:
        return self.encoding.decode(token_ids)
```

**Tokenization Example**:
```
"Hello world!" → [15496, 995, 0]
# "Hello" = 15496
# " world" = 995 (note the space is included)
# "!" = 0
```

**Why BPE (Byte-Pair Encoding)?**
- Balances vocabulary size and sequence length
- Handles rare words by breaking them into subwords
- Shared across many models (GPT-2, GPT-3, etc.)

### 3. Embeddings (`src/model/embeddings.py`)

```python
class TransformerEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, max_seq_len, dropout):
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device)
        
        tok_emb = self.token_embedding(x)      # [batch, seq, d_model]
        pos_emb = self.position_embedding(positions)  # [seq, d_model]
        
        return self.dropout(tok_emb + pos_emb)
```

**Key Points**:
- Token embedding: Lookup table from token ID to vector
- Position embedding: Learned positions (GPT-2 style)
- Alternative: Sinusoidal (original Transformer) or RoPE (modern LLMs)

### 4. Attention (`src/model/attention.py`)

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, max_seq_len, dropout):
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        # Combined QKV projection (more efficient)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        # Causal mask
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer("causal_mask", mask)
    
    def forward(self, x, kv_cache=None):
        batch, seq_len, _ = x.shape
        
        # Project to Q, K, V
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Reshape for multi-head: [batch, seq, d] → [batch, heads, seq, head_dim]
        q = q.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Apply causal mask
        scores = scores.masked_fill(self.causal_mask[:seq_len, :seq_len] == 0, float('-inf'))
        
        # Softmax and apply to values
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        
        # Reshape back and project
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.out_proj(out)
```

**KV-Cache** (for efficient inference):
```python
# During generation, we cache K and V from previous tokens
# So we only compute Q for the new token

if kv_cache is not None:
    cached_k, cached_v = kv_cache
    k = torch.cat([cached_k, k], dim=2)  # Append new K
    v = torch.cat([cached_v, v], dim=2)  # Append new V
```

### 5. Feed-Forward Network (`src/model/feedforward.py`)

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        self.fc1 = nn.Linear(d_model, d_ff)     # Expand
        self.fc2 = nn.Linear(d_ff, d_model)     # Contract
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.fc1(x)           # [batch, seq, d_model] → [batch, seq, d_ff]
        x = self.activation(x)    # Non-linearity
        x = self.fc2(x)           # [batch, seq, d_ff] → [batch, seq, d_model]
        return self.dropout(x)
```

### 6. Transformer Block (`src/model/transformer_block.py`)

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, max_seq_len, dropout):
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
    
    def forward(self, x, kv_cache=None):
        # Pre-Norm Attention with residual
        attn_out, new_cache = self.attn(self.ln1(x), kv_cache)
        x = x + attn_out
        
        # Pre-Norm FFN with residual
        x = x + self.ffn(self.ln2(x))
        
        return x, new_cache
```

### 7. Complete Model (`src/model/tinyllm.py`)

```python
class TinyLLM(nn.Module):
    def __init__(self, config: TinyLLMConfig):
        self.embeddings = TransformerEmbedding(...)
        
        self.blocks = nn.ModuleList([
            TransformerBlock(...) for _ in range(config.n_layers)
        ])
        
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size)
        
        # Weight tying
        self.lm_head.weight = self.embeddings.token_embedding.weight
    
    def forward(self, input_ids):
        x = self.embeddings(input_ids)
        
        for block in self.blocks:
            x, _ = block(x)
        
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        return logits  # [batch, seq_len, vocab_size]
```

---

## Training Process

### Loss Function: Cross-Entropy

For each position, we compute the cross-entropy loss between:
- Predicted probability distribution over vocabulary
- Actual next token (one-hot encoded)

```python
def compute_loss(logits, labels):
    # logits: [batch, seq_len, vocab_size]
    # labels: [batch, seq_len]
    
    # Shift: predict token t+1 from position t
    shift_logits = logits[:, :-1, :]   # All but last position
    shift_labels = labels[:, 1:]       # All but first token
    
    loss = F.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1)
    )
    return loss
```

**Example**:
```
Input:  [The, cat, sat, on]
Target: [cat, sat, on, mat]

Position 0: Predict "cat" given "The"
Position 1: Predict "sat" given "The cat"
Position 2: Predict "on" given "The cat sat"
Position 3: Predict "mat" given "The cat sat on"
```

### Optimizer: AdamW

```python
optimizer = AdamW(
    model.parameters(),
    lr=3e-4,           # Learning rate
    betas=(0.9, 0.95), # Momentum parameters
    weight_decay=0.1,  # L2 regularization (decoupled)
    eps=1e-8           # Numerical stability
)
```

**Why AdamW?**
- Adam with decoupled weight decay
- Works well for transformers
- Used by GPT-2, GPT-3, and most modern LLMs

### Learning Rate Schedule

```
Learning Rate
     ^
     │    ╭──────────────────────────╮
     │   ╱                            ╲
     │  ╱                              ╲
     │ ╱                                ╲
     │╱                                  ╲______
     └─────────────────────────────────────────> Steps
        Warmup     Peak          Cosine Decay
```

```python
# Warmup: Linearly increase LR from 0 to peak
if step < warmup_steps:
    lr = peak_lr * (step / warmup_steps)

# Decay: Cosine annealing to 10% of peak
else:
    lr = peak_lr * 0.1 + 0.9 * peak_lr * (1 + cos(π * progress)) / 2
```

### Gradient Clipping

Prevents exploding gradients:

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### Training Loop

```python
for epoch in range(num_epochs):
    for batch in dataloader:
        # Forward pass
        logits = model(batch)
        loss = compute_loss(logits, batch)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        clip_grad_norm_(model.parameters(), 1.0)
        
        # Update weights
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
```

---

## Inference & Generation

### Autoregressive Generation

Generate one token at a time, feeding output back as input:

```python
def generate(prompt, max_tokens):
    tokens = tokenizer.encode(prompt)
    
    for _ in range(max_tokens):
        # Get logits for last position
        logits = model(tokens)[:, -1, :]
        
        # Sample next token
        next_token = sample(logits)
        
        # Append to sequence
        tokens.append(next_token)
        
        # Stop if EOS
        if next_token == eos_token_id:
            break
    
    return tokenizer.decode(tokens)
```

### Sampling Strategies

#### 1. Greedy (Temperature = 0)
Pick the highest probability token:
```python
next_token = logits.argmax()
```

#### 2. Temperature Sampling
Adjust probability distribution sharpness:
```python
logits = logits / temperature
probs = F.softmax(logits, dim=-1)
next_token = torch.multinomial(probs, 1)
```

| Temperature | Effect |
|-------------|--------|
| 0.0 | Greedy (deterministic) |
| 0.7 | Balanced creativity |
| 1.0 | Original distribution |
| 1.5+ | Very random/creative |

#### 3. Top-K Sampling
Only consider the K most likely tokens:
```python
top_k_logits, top_k_indices = logits.topk(k)
probs = F.softmax(top_k_logits, dim=-1)
idx = torch.multinomial(probs, 1)
next_token = top_k_indices[idx]
```

#### 4. Top-P (Nucleus) Sampling
Consider tokens until cumulative probability reaches P:
```python
sorted_probs, sorted_indices = probs.sort(descending=True)
cumulative = sorted_probs.cumsum(dim=-1)
mask = cumulative <= p
# Keep only tokens within nucleus
```

### KV-Cache for Efficient Generation

Without cache: Recompute attention for all tokens every step (O(n²))
With cache: Only compute for new token, reuse previous K,V (O(n))

```python
# First forward pass
logits, kv_cache = model(prompt_tokens, kv_cache=None)

# Subsequent steps
for _ in range(max_tokens):
    logits, kv_cache = model(new_token, kv_cache=kv_cache)
    next_token = sample(logits[:, -1, :])
```

---

## Scaling Laws

### Chinchilla Scaling Laws

Optimal compute allocation:

```
Optimal Parameters ≈ C^0.5
Optimal Tokens ≈ C^0.5

Where C = compute budget
```

| Model | Parameters | Training Tokens |
|-------|------------|-----------------|
| GPT-3 | 175B | 300B |
| Chinchilla | 70B | 1.4T |
| LLaMA | 65B | 1.4T |
| GPT-4 | ~1.7T | ~13T (estimated) |

### Emergent Abilities

Certain capabilities only appear at scale:

| Capability | Appears Around |
|------------|---------------|
| In-context learning | ~1B parameters |
| Chain-of-thought reasoning | ~10B parameters |
| Complex reasoning | ~100B parameters |

---

## References

1. **"Attention Is All You Need"** - Vaswani et al., 2017
   - Original Transformer architecture

2. **"Language Models are Unsupervised Multitask Learners"** (GPT-2) - Radford et al., 2019
   - Decoder-only architecture, pre-LayerNorm

3. **"Language Models are Few-Shot Learners"** (GPT-3) - Brown et al., 2020
   - Scaling laws, in-context learning

4. **"Training Compute-Optimal Large Language Models"** (Chinchilla) - Hoffmann et al., 2022
   - Optimal parameter/data ratio

5. **"LLaMA: Open and Efficient Foundation Language Models"** - Touvron et al., 2023
   - RMSNorm, SwiGLU, RoPE

6. **"FlashAttention"** - Dao et al., 2022
   - Memory-efficient attention

---

## Appendix: Quick Reference

### Model Size Calculation

```python
def count_parameters(config):
    # Embeddings
    token_emb = config.vocab_size * config.d_model
    pos_emb = config.max_seq_len * config.d_model
    
    # Per layer
    attn = 4 * config.d_model * config.d_model  # QKV + out
    ffn = 2 * config.d_model * config.d_ff
    ln = 4 * config.d_model  # 2 layer norms
    per_layer = attn + ffn + ln
    
    # Total
    total = token_emb + pos_emb + (per_layer * config.n_layers)
    return total
```

### Inference Speed

```
Tokens per second ≈ 1 / (forward_pass_time + sampling_time)

With KV-Cache:
- First token: O(seq_len × n_layers × d_model²)
- Subsequent: O(n_layers × d_model²)
```

### Memory Usage

```
Training Memory = Model + Gradients + Optimizer States + Activations
                ≈ 2P + 2P + 8P + A
                ≈ 12P + A  (for AdamW with FP32)

Where P = parameters, A = activation memory

Inference Memory = Model + KV-Cache
                 ≈ 2P + (2 × n_layers × seq_len × d_model × batch_size)
```

---

*Document Version: 1.0*
*Last Updated: January 2026*
*Author: TinyLLM Team*
