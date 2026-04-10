"""
transformer_model.py
====================
GPT-style Transformer language model implemented 100% from scratch.

Components (all manual – no nn.Transformer):
  1. PositionalEncoding       – sinusoidal sin / cos encoding
  2. ScaledDotProductAttention – causal (autoregressive) masked attention
  3. MultiHeadAttention        – h parallel attention heads
  4. FeedForwardNetwork        – position-wise FFN (Linear → ReLU → Linear)
  5. TransformerBlock          – Pre-LayerNorm + residual connections
  6. GPTLanguageModel          – embedding + stack of blocks + LM head

Model config (defaults):
    d_model        = 128
    num_heads      = 4
    num_layers     = 2
    d_ff           = 512
    max_seq_length = 32
    dropout        = 0.1
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Sinusoidal Positional Encoding
# ---------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    """
    Fixed (non-learnable) sinusoidal positional encoding.

    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    The encoding is added to the token embeddings to give the model
    information about the position of each token in the sequence.

    Shape: (1, max_seq_length, d_model)  – broadcast over batch
    """

    def __init__(self, d_model: int, max_seq_length: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Build the positional encoding matrix once; register as a non-parameter buffer
        # so it is saved with the model state and moved to the right device automatically.
        pe      = torch.zeros(max_seq_length, d_model)                    # (T, d_model)
        pos     = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)  # (T, 1)
        # Division term: 1 / 10000^(2i / d_model) computed in log-space for stability
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )                                                                   # (d_model/2,)

        pe[:, 0::2] = torch.sin(pos * div_term)   # even indices → sin
        pe[:, 1::2] = torch.cos(pos * div_term)   # odd  indices → cos

        pe = pe.unsqueeze(0)                       # (1, T, d_model) for easy broadcasting
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (batch, seq_len, d_model)

        Returns:
            Tensor of the same shape with positional information added.
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]           # broadcast over batch dimension
        return self.dropout(x)


# ---------------------------------------------------------------------------
# 2. Scaled Dot-Product Attention  (causal / autoregressive)
# ---------------------------------------------------------------------------
class ScaledDotProductAttention(nn.Module):
    """
    Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V

    A causal mask is applied so that position i can only attend
    to positions j ≤ i (no future leakage).

    dropout is applied to the attention weights for regularisation.
    """

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        Q: torch.Tensor,        # (batch, heads, seq, d_k)
        K: torch.Tensor,        # (batch, heads, seq, d_k)
        V: torch.Tensor,        # (batch, heads, seq, d_v)
        mask: torch.Tensor = None,   # (1, 1, seq, seq) boolean mask
    ) -> torch.Tensor:
        d_k = Q.size(-1)

        # Raw attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)  # (B, H, T, T)

        # Apply causal mask: fill future positions with -inf so softmax → 0
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        # Softmax over the key dimension → attention weights
        attn_weights = F.softmax(scores, dim=-1)   # (B, H, T, T)

        # Replace NaN that can appear when an entire row is -inf (very short seqs)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values
        output = torch.matmul(attn_weights, V)     # (B, H, T, d_v)
        return output


# ---------------------------------------------------------------------------
# 3. Multi-Head Attention
# ---------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    """
    Multi-head attention projects Q, K, V into h subspaces,
    runs scaled dot-product attention in each, then concatenates
    and projects back to d_model.

    d_k = d_v = d_model // num_heads   (must divide evenly)
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.num_heads = num_heads
        self.d_k       = d_model // num_heads   # dimension per head

        # Projection matrices for Q, K, V, and the output
        self.W_q   = nn.Linear(d_model, d_model, bias=False)
        self.W_k   = nn.Linear(d_model, d_model, bias=False)
        self.W_v   = nn.Linear(d_model, d_model, bias=False)
        self.W_out = nn.Linear(d_model, d_model, bias=False)

        self.attn    = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(p=dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reshape from (B, T, d_model) → (B, H, T, d_k).
        Splits the embedding dimension into H heads.
        """
        B, T, _ = x.shape
        x = x.view(B, T, self.num_heads, self.d_k)   # (B, T, H, d_k)
        return x.transpose(1, 2)                       # (B, H, T, d_k)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inverse of _split_heads: (B, H, T, d_k) → (B, T, d_model).
        """
        B, H, T, d_k = x.shape
        x = x.transpose(1, 2).contiguous()            # (B, T, H, d_k)
        return x.view(B, T, H * d_k)                  # (B, T, d_model)

    def forward(
        self,
        x: torch.Tensor,           # (B, T, d_model)
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        # Project inputs into Q, K, V
        Q = self._split_heads(self.W_q(x))  # (B, H, T, d_k)
        K = self._split_heads(self.W_k(x))
        V = self._split_heads(self.W_v(x))

        # Scaled dot-product attention (causal)
        attn_output = self.attn(Q, K, V, mask)  # (B, H, T, d_k)

        # Merge heads and apply output projection
        out = self._merge_heads(attn_output)     # (B, T, d_model)
        out = self.W_out(out)                    # (B, T, d_model)
        return out


# ---------------------------------------------------------------------------
# 4. Position-wise Feed-Forward Network
# ---------------------------------------------------------------------------
class FeedForwardNetwork(nn.Module):
    """
    FFN(x) = Linear(ReLU(Linear(x)))

    Expands the representation to d_ff then projects back to d_model.
    Applied independently at each position.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout  = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expand → ReLU → dropout → contract
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ---------------------------------------------------------------------------
# 5. Transformer Block  (Pre-LayerNorm variant, GPT-2 style)
# ---------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    """
    Pre-LayerNorm Transformer block:

        x = x + MHA(LayerNorm(x))      ← self-attention sub-layer
        x = x + FFN(LayerNorm(x))      ← feed-forward sub-layer

    Pre-LN (norm before the sub-layer) is more stable to train than
    the original Post-LN formulation.
    """

    def __init__(
        self,
        d_model   : int,
        num_heads : int,
        d_ff      : int,
        dropout   : float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn  = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn   = FeedForwardNetwork(d_model, d_ff, dropout)
        self.drop  = nn.Dropout(p=dropout)

    def forward(
        self,
        x   : torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        # Self-attention sub-layer with pre-norm + residual
        x = x + self.drop(self.attn(self.norm1(x), mask))
        # FFN sub-layer with pre-norm + residual
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# 6. Full GPT-style Language Model
# ---------------------------------------------------------------------------
class GPTLanguageModel(nn.Module):
    """
    Full autoregressive GPT-style language model.

    Architecture:
        Token Embedding (vocab_size → d_model)
      + Positional Encoding (sinusoidal, non-learnable)
        ↓
        [TransformerBlock] × num_layers
        ↓
        Final LayerNorm
        ↓
        Linear LM head (d_model → vocab_size)

    Output:
        logits : (batch_size, seq_length, vocab_size)
        No softmax is applied here; CrossEntropyLoss expects raw logits.
    """

    def __init__(
        self,
        vocab_size    : int,
        d_model       : int   = 128,
        num_heads     : int   = 4,
        num_layers    : int   = 2,
        d_ff          : int   = 512,
        max_seq_length: int   = 32,
        dropout       : float = 0.1,
        pad_idx       : int   = 0,
    ) -> None:
        super().__init__()

        self.d_model        = d_model
        self.max_seq_length = max_seq_length

        # Token embedding table
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)

        # Sinusoidal positional encoding (added to embeddings)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_length, dropout)

        # Stack of Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # Final layer norm (Pre-LN models need this after the last block)
        self.final_norm = nn.LayerNorm(d_model)

        # Language model head: projects d_model → vocab_size (no bias, standard GPT practice)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: share the embedding weights with the LM head.
        # This regularises the model and reduces parameter count.
        self.lm_head.weight = self.token_embedding.weight

        # Build the causal mask once; register as buffer so it moves with the model
        self._build_causal_mask(max_seq_length)

        # Initialise weights using a GPT-like scheme
        self.apply(self._init_weights)

    # ------------------------------------------------------------------
    # Causal (lower-triangular) mask
    # ------------------------------------------------------------------
    def _build_causal_mask(self, seq_length: int) -> None:
        """
        Creates a lower-triangular boolean mask of shape (1, 1, T, T).
        Position (i, j) is True  if j ≤ i  (allowed to attend)
                         False if j >  i  (future — blocked)
        """
        mask = torch.tril(torch.ones(seq_length, seq_length, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.unsqueeze(0).unsqueeze(0))

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------
    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """
        Normal initialisation for Linear and Embedding layers.
        LayerNorm weights are left at the PyTorch default (ones / zeros).
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids : (batch_size, seq_length)  LongTensor of token ids

        Returns:
            logits : (batch_size, seq_length, vocab_size)
        """
        B, T = token_ids.shape
        assert T <= self.max_seq_length, (
            f"Input sequence length {T} exceeds max_seq_length {self.max_seq_length}"
        )

        # 1. Token embeddings scaled by sqrt(d_model) (standard GPT practice)
        x = self.token_embedding(token_ids) * math.sqrt(self.d_model)  # (B, T, d_model)

        # 2. Add positional encoding
        x = self.pos_encoding(x)  # (B, T, d_model)

        # 3. Slice causal mask to the current sequence length
        mask = self.causal_mask[:, :, :T, :T]  # (1, 1, T, T)

        # 4. Pass through each Transformer block
        for block in self.blocks:
            x = block(x, mask)

        # 5. Final layer norm
        x = self.final_norm(x)  # (B, T, d_model)

        # 6. LM head: project to vocabulary logits
        logits = self.lm_head(x)  # (B, T, vocab_size)
        return logits

    # ------------------------------------------------------------------
    # Utility: parameter count
    # ------------------------------------------------------------------
    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    VOCAB_SIZE = 5000

    model = GPTLanguageModel(
        vocab_size     = VOCAB_SIZE,
        d_model        = 128,
        num_heads      = 4,
        num_layers     = 2,
        d_ff           = 512,
        max_seq_length = 32,
        dropout        = 0.1,
    )
    print(model)
    print(f"\nTrainable parameters: {model.count_parameters():,}")

    # Fake batch
    batch    = torch.randint(0, VOCAB_SIZE, (32, 32))   # (B=32, T=32)
    logits   = model(batch)
    print(f"\nInput  shape : {batch.shape}")
    print(f"Output shape : {logits.shape}")   # Expected: (32, 32, 5000)
    assert logits.shape == (32, 32, VOCAB_SIZE), "Output shape mismatch!"
    print("Shape assertion passed ✓")
