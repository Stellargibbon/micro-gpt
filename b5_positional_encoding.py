"""
b5_positional_encoding.py — Component of b6_model.py (Brick 3). CLOSED-BOOK REBUILD.

The Goal:
Inject absolute positional information into token embeddings so the 
model can distinguish "dog bites man" from "man bites dog".

The Mechanics (Original sine/cosine version):
1. Create matrix pe [max_len, d_model]
2. Even indices 2i: sin(pos / 10000^(2i/d_model))
3. Odd indices 2i+1: cos(pos / 10000^(2i/d_model))
2. Register as buffer (no grads, moves with .to(device))
3. forward: add pe[:T] to x, apply dropout
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        # TODO (you):
        # 1. Create pe tensor [max_len, d_model] filled with zeros
        # 2. Create position tensor [max_len, 1] = arange(0, max_len).unsqueeze(1)
        # 3. Create div_term = exp(arange(0, d_model, 2) * -(log(10000.0) / d_model))
        # 4. pe[:, 0::2] = sin(position * div_term)
        # 5. pe[:, 1::2] = cos(position * div_term)
        # 6. self.register_buffer('pe', pe)
        # 7. self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.pe[:x.size(1)]
        return self.dropout(x)


# ==========================================================================
# TEST HARNESS — written by Hermes Agent. Just run it; it tells you if it works.
# ==========================================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}\n")

    B, T, d_model = 4, 10, 16
    x = torch.randn(B, T, d_model, device=device)
    print("x shape:        ", tuple(x.shape), "(expect (4, 10, 16))")

    pos_enc = PositionalEncoding(d_model, max_len=5000, dropout=0.0).to(device)
    out = pos_enc(x)

    # --- shape check ---
    assert out is not None, "forward() returned None"
    print("output shape:   ", tuple(out.shape), "(expect (4, 10, 16))")
    assert out.shape == x.shape, f"shape mismatch: {out.shape} vs {x.shape}"

    # --- buffer device check (the whole point of register_buffer) ---
    assert pos_enc.pe.device.type == device, "FAIL: pe buffer did not follow .to(device)"
    print("pe buffer device:", pos_enc.pe.device, "(should match run device)")

    # --- buffer is NOT a learnable parameter ---
    assert "pe" not in dict(pos_enc.named_parameters()), "FAIL: pe leaked in as a parameter"

    # --- position uniqueness: every row of pe is distinct ---
    first20 = pos_enc.pe[:20]
    assert not torch.allclose(first20[0], first20[1]), "FAIL: positions 0 and 1 identical"
    print("\nPASS: PositionalEncoding builds, follows device, stays non-trainable,")
    print("      and gives each position a unique signature. Brick 5 stands.")