"""
b2_multihead_attention.py — Brick 2 (the real one). CLOSED-BOOK REBUILD.

RULE (same as attention.py): I type the MultiHeadAttention class from my head.
Syntax lookup allowed. Logic autofill OFF. The agent set up this scaffold +
the test harness and will catch typos — it does NOT hand me the line.

WHY THIS BRICK MATTERS:
Single-head attention (attention.py) gives ONE view of the sequence. Multi-head
splits d_model into `num_heads` parallel subspaces, runs attention in each, then
concatenates. Each head can specialize (one tracks syntax, one tracks long-range,
etc.). This is the version that actually makes transformers work.

THE NEW MECHANIC vs single-head (this is the whole fight):
The math per head is IDENTICAL to attention.py. What's new is the RESHAPE that
carves d_model into heads and puts them on their own axis so they attend in
parallel, then stitches them back. Get the shapes right and you're done.

TARGET shape journey:
    x[B, T, d_model]
      -> Q,K,V[B, T, d_model]                 (project, like before)
      -> reshape each to [B, T, num_heads, d_head]   where d_head = d_model // num_heads
      -> transpose to [B, num_heads, T, d_head]       (heads become a batch dim)
      -> scores[B, num_heads, T, T]            (attend WITHIN each head)
      -> softmax over last dim -> weights @ V -> [B, num_heads, T, d_head]
      -> transpose back + merge heads -> [B, T, d_model]
      -> final output projection W_o -> [B, T, d_model]

CONSTRAINTS (the scaffold enforces these so the test can check you):
    - d_model must be divisible by num_heads  (assert it in __init__)
    - d_head = d_model // num_heads
    - one extra projection vs single-head: W_o, the output mix after concat
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        # 1. Unpack
        B, T, _ = x.shape
        
        # 2. Project
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        
        # 3. Reshape & Transpose
        Q = Q.view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        
        # 4. Scores
        scores = Q @ K.transpose(-2, -1)
        
        # 5. Scale
        scores = scores / (self.d_head ** 0.5)

        # === CAUSAL MASK (the rep — you fill these two blanks) ===
        # position t must attend only to positions 0..t. block the future.
        # shape of mask: [T, T].  1 = allowed (lower triangle), 0 = blocked (strict upper)
        # hints you may reach for: torch.tril, torch.ones — register a buffer, or build per-call from T
        # then push blocked entries of `scores` to -inf BEFORE softmax so they get zeroed out
        # (masked_fill takes the mask + a fill value)

        mask = torch.tril(torch.ones(T, T, device=x.device))
        # (broadcasting handles the [B, num_heads, T, T] scores — mask is [T,T], broadcasts to last 2 dims)
        scores = scores.masked_fill(mask == 0, float("-inf"))

        # === end rep ===

        # 6. Softmax
        weights = F.softmax(scores, dim=-1)
        
        # 7. Apply
        out = weights @ V
        
        # 8. Merge
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        
        # 9. Output
        return self.W_o(out)


# ==========================================================================
# TEST HARNESS — written by Hermes Agent. Just run it; it tells you if it works.
#   .venv/bin/python b2_multihead_attention.py
# ==========================================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}\n")

    B, T, d_model, num_heads = 4, 10, 16, 4
    x = torch.randn(B, T, d_model, device=device, requires_grad=True)
    print("x shape:        ", tuple(x.shape), "(expect (4, 10, 16))")

    attn = MultiHeadAttention(d_model, num_heads).to(device)
    out = attn(x)

    # --- shape check ---
    assert out is not None, "forward() returned None — did you fill it in?"
    print("output shape:   ", tuple(out.shape), "(expect (4, 10, 16))")
    assert out.shape == x.shape, f"shape mismatch: {out.shape} vs {x.shape}"

    # --- the head-split actually happened check ---
    # If you forgot W_o or the reshape, output still might be 16-wide by luck.
    # This checks gradients flow through W_o specifically (the new brick).
    loss = out.sum()
    loss.backward()
    assert x.grad is not None, "FAIL: no gradient reached x"
    assert hasattr(attn, "W_o"), "FAIL: no W_o projection — heads never got mixed back"
    assert attn.W_o.weight.grad is not None, "FAIL: W_o got no gradient — is it wired into forward()?"

    # --- divisibility guard check ---
    try:
        bad = MultiHeadAttention(d_model=16, num_heads=5)
        print("\nWARN: d_model=16 not divisible by 5 heads but no assert fired — add the guard.")
    except AssertionError:
        print("divisibility guard: [PASS]")

    print("\nPASS: multi-head shapes flow and W_o is wired. Brick 2 stands.")
