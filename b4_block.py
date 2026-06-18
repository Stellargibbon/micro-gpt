"""
b4_block.py — Brick 2. CLOSED-BOOK REBUILD.

The Goal:
Wire Multi-Head Attention and Feed-Forward together with the two most 
important stabilizing mechanics in deep learning: Residual Connections 
and Layer Normalization ("Add & Norm").

The Mechanics (Standard "Add & Norm"):
For each sub-layer, the flow is:
1. Pass x through the sub-layer.
2. Add the original x to the output (Residual Connection).
3. Pass the result through Layer Normalization.
"""

import torch
import torch.nn as nn
from b2_multihead_attention import MultiHeadAttention
from b3_feed_forward import FeedForward


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.norm1(x + self.mha(x))
        x = self.norm2(x + self.ffn(x))
        return x


# ==========================================================================
# TEST HARNESS — written by Hermes Agent. Just run it; it tells you if it works.
# ==========================================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}\n")

    B, T, d_model, num_heads = 4, 10, 16, 4
    x = torch.randn(B, T, d_model, device=device, requires_grad=True)
    print("x shape:        ", tuple(x.shape), "(expect (4, 10, 16))")

    block = TransformerBlock(d_model, num_heads).to(device)
    out = block(x)

    # --- shape check ---
    assert out is not None, "forward() returned None"
    print("output shape:   ", tuple(out.shape), "(expect (4, 10, 16))")
    assert out.shape == x.shape, f"shape mismatch: {out.shape} vs {x.shape}"

    # --- gradient check ---
    loss = out.sum()
    loss.backward()
    assert x.grad is not None, "FAIL: no gradient reached x"
    assert block.norm1.weight.grad is not None, "FAIL: norm1 got no gradient"
    assert block.norm2.weight.grad is not None, "FAIL: norm2 got no gradient"

    print("\nPASS: TransformerBlock Add & Norm flows perfectly. Brick 4 stands.")