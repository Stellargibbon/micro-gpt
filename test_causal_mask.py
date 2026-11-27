"""
test_causal_mask.py - the causality test.

If the causal mask is correct, changing the input at positions t+1..T-1
must NOT change the output at positions 0..t. Position t can only see
positions 0..t (past + self), never the future.

If this FAILS, the mask is missing or wrong - and training is hollow
(the model is peeking at its own answer). Don't train until it passes.
"""
import torch
from bricks.b2_multihead_attention import MultiHeadAttention


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    B, T, d_model, num_heads = 1, 8, 16, 4
    mha = MultiHeadAttention(d_model, num_heads).to(device).eval()

    x = torch.randn(B, T, d_model, device=device)
    out_before = mha(x)

    ok = True
    for t in range(T):
        # alter ONLY positions strictly after t (the future of position t)
        xc = x.clone()
        if t + 1 < T:
            xc[:, t + 1:, :] = torch.randn(B, T - t - 1, d_model, device=device) * 100.0
        oc = mha(xc)
        # output at positions 0..t must be unchanged (they can't see beyond t)
        if not torch.allclose(out_before[:, :t + 1, :], oc[:, :t + 1, :], atol=1e-5):
            ok = False
            print(f"  LEAK at position {t}: output[0..{t}] changed when only positions {t + 1}..{T - 1} were altered")
            break

    if ok:
        print("PASS: causal mask holds - output[t] is independent of input[t+1:]. safe to train.")
    else:
        print("FAIL: future leaks into past - mask is missing or broken. training would be hollow.")


if __name__ == "__main__":
    main()