"""
b6_model.py — Brick 3. CLOSED-BOOK REBUILD. THE ASSEMBLY.

The Goal:
Tie all five bricks into one engine. Map token ids -> vectors, inject
position, run through a stack of N transformer blocks, normalize, and
project back out to vocabulary logits.

The Data Flow:
  token ids [B, T]
    -> token embedding      -> [B, T, d_model]
    -> positional encoding  -> [B, T, d_model]   (Brick 5)
    -> N x TransformerBlock -> [B, T, d_model]   (Brick 4)
    -> final LayerNorm      -> [B, T, d_model]
    -> output head (Linear) -> [B, T, vocab_size]

Two new mechanics:
  - nn.Embedding(vocab_size, d_model): integer-id -> vector lookup table.
  - nn.ModuleList([...]): registers a stack of blocks so the optimizer
    actually sees their parameters (a plain list would hide them).
"""

import torch
import torch.nn as nn
from b4_block import TransformerBlock
from b5_positional_encoding import PositionalEncoding


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        max_len: int = 5000,
        dropout: float = 0.1,
    ):
        super().__init__()
        # 1. token embedding: lookup table, args (vocab_size, d_model)
        self.token_emb =nn.Embedding(vocab_size,d_model)
        # 2. positional encoding (Brick 5 class), args (d_model, max_len, dropout)
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        # 3. block stack: a ModuleList holding num_layers TransformerBlocks,
        #    each built with (d_model, num_heads). Use a list comprehension.
        self.blocks = nn.ModuleList([TransformerBlock(d_model, num_heads) for _ in range(num_layers)])
        # 4. final LayerNorm over the d_model dimension
        self.norm = nn.LayerNorm(d_model)
        # 5. output head: Linear projecting d_model -> vocab_size
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        # idx shape: [B, T]  (integer token ids)
        # 1. embed ids with token_emb            -> [B, T, d_model]
        x = self.token_emb(idx)
        # 2. pass x through pos_enc              -> [B, T, d_model]
        x = self.pos_enc(x)
        # 3. loop: feed x through each block in self.blocks, reassigning x
        # (write the for-loop here)
        # 4. pass x through self.norm
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)        # 5. pass x through self.head            -> [B, T, vocab_size]
        logits = self.head(x)
        # 6. return the logits
        return logits


# ==========================================================================
# TEST HARNESS — written by Hermes Agent. Just run it; it tells you if it works.
# ==========================================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}\n")

    vocab_size, d_model, num_heads, num_layers = 100, 32, 4, 2
    B, T = 4, 10

    model = GPT(vocab_size, d_model, num_heads, num_layers).to(device)
    idx = torch.randint(0, vocab_size, (B, T), device=device)
    print("input shape:    ", tuple(idx.shape), "(expect (4, 10))")

    logits = model(idx)

    # --- shape check ---
    print("output shape:   ", tuple(logits.shape), "(expect (4, 10, 100))")
    assert logits.shape == (B, T, vocab_size), f"shape mismatch: {logits.shape}"

    # --- gradient check ---
    loss = logits.sum()
    loss.backward()
    assert model.token_emb.weight.grad is not None, "FAIL: token_emb got no gradient"
    assert model.head.weight.grad is not None, "FAIL: head got no gradient"
    assert model.blocks[0].mha.W_q.weight.grad is not None, "FAIL: blocks got no gradient"

    # --- parameter count ---
    n_params = sum(p.numel() for p in model.parameters())
    print(f"total params:   {n_params:,}")

    print("\nPASS: GPT assembles all 5 bricks, shapes flow end-to-end,")
    print("      gradients reach every layer. Brick 6 stands.")