"""
b1_attention.py — Brick 1 of the keystone. CLOSED-BOOK REBUILD.

RULE: I type the SelfAttention class from my head. Syntax lookup allowed,
no peeking at my earlier scratch implementations of attention.

The scaffold below (imports, test harness, shape checks) is set up for me.
My job: fill in the class body. The test at the bottom tells me if it works.

TARGET shape journey (this IS the algorithm):
    x[4, 10, 16]  ->  Q,K,V[4,10,16]  ->  scores[4,10,10]  ->  softmax
    ->  weights[4,10,10]  ->  @V  ->  out[4,10,16]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        #  TODO (me): define the three projections that turn x into Q, K, V.
        #            What layer type? What in/out dims?
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        pass

    def forward(self, x):
        # TODO (me): the 6-stage journey, from memory.
        #   1. project x -> Q, K, V
        #   2. scores = Q @ K-transposed   (which dims do I swap?)
        #   3. scale   (by what? why?)
        #   4. softmax (over which dim? why that one?)
        #   5. blend   weights @ V
        #   6. return the context-aware output
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        scores = Q @ K.transpose(-1,-2)
        d_k = Q.size(-1)
        weights = F.softmax(scores/(d_k ** 0.5), dim=-1)
        output = weights @ V 
        return output


# ==========================================================================
# TEST HARNESS (set up for me — just run it; this is how I know it works)
# ==========================================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}")

    batch_size, seq_len, d_model = 4, 10, 16
    x = torch.randn(batch_size, seq_len, d_model, device=device)
    print("x shape:        ", tuple(x.shape), "(expect (4, 10, 16))")

    attn = SelfAttention(d_model).to(device)
    out = attn(x)

    # --- shape checks ---
    assert out is not None, "forward() returned None — did you fill it in?"
    print("output shape:   ", tuple(out.shape), "(expect (4, 10, 16))")
    assert out.shape == x.shape, f"shape mismatch: {out.shape} vs {x.shape}"
    print("\nPASS: shapes flow, attention runs on", device)
