"""
b3_feed_forward.py — Brick 3. CLOSED-BOOK REBUILD.

The Goal:
Take the output of the Multi-Head Attention block (shape [B, T, d_model]) 
and pass it through a small MLP to allow the model to learn non-linear 
combinations of the features *after* attention has mixed the tokens.

The Mechanics:
1. Project up from d_model to d_ff (where d_ff = 4 * d_model).
2. Apply a non-linearity (nn.GELU()).
3. Project back down from d_ff to d_model.
"""

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_ff = 4 * d_model
        self.up_proj = nn.Linear(d_model, self.d_ff)
        self.down_proj = nn.Linear(self.d_ff, d_model)
        self.act = nn.GELU()

    def forward(self, x):
        return self.down_proj(self.act(self.up_proj(x)))


# ==========================================================================
# TEST HARNESS — written by Hermes Agent. Just run it; it tells you if it works.
# ==========================================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}\n")

    B, T, d_model = 4, 10, 16
    x = torch.randn(B, T, d_model, device=device, requires_grad=True)
    print("x shape:        ", tuple(x.shape), "(expect (4, 10, 16))")

    ffn = FeedForward(d_model).to(device)
    out = ffn(x)

    # --- shape check ---
    assert out is not None, "forward() returned None"
    print("output shape:   ", tuple(out.shape), "(expect (4, 10, 16))")
    assert out.shape == x.shape, f"shape mismatch: {out.shape} vs {x.shape}"

    # --- gradient check ---
    loss = out.sum()
    loss.backward()
    assert x.grad is not None, "FAIL: no gradient reached x"
    assert ffn.up_proj.weight.grad is not None, "FAIL: up_proj got no gradient"
    assert ffn.down_proj.weight.grad is not None, "FAIL: down_proj got no gradient"

    print("\nPASS: FeedForward shapes flow and gradients are wired. Brick 3 stands.")
