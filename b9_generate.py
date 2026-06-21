"""
b9_generate.py — Brick 9. Autoregressive text generation.

Loads the saved checkpoint if it exists (no retraining), else trains first.
Feed a seed, predict next char, append, repeat.

Sampling: softmax(last_logits / temperature) then multinomial. argmax collapses
(one char forever on a small vocab); sampled softmax gives variety. Lower
temp = greedy-ish, higher temp = looser.
"""

import pathlib
import torch

from b8_train import train, BLOCK_SIZE, CKPT_PATH, D_MODEL, NUM_HEADS, NUM_LAYERS
from b6_model import GPT
from b7_data import CharDataset


def load_or_train(device):
    """Load the checkpoint if it exists, otherwise train a fresh model."""
    if pathlib.Path(CKPT_PATH).exists():
        from b8_train import load_text
        dataset = CharDataset(load_text(), BLOCK_SIZE)
        model = GPT(vocab_size=dataset.vocab_size, d_model=D_MODEL,
                    num_heads=NUM_HEADS, num_layers=NUM_LAYERS).to(device)
        ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"[load] {CKPT_PATH} (epoch {ckpt['epoch']})")
        return model, dataset
    print("[no checkpoint] training from scratch...")
    model, dataset = train()
    if model is None:
        raise SystemExit("blocked: no checkpoint AND training not armed. "
                         "Run `touch ARMED` then `python b8_train.py`, or load an existing checkpoint.")
    return model, dataset


@torch.no_grad()
def generate(model, dataset, seed: str, n_new: int = 200, device: str = "cpu",
             temperature: float = 0.8):
    model.eval()
    ids = [dataset.char2int[c] for c in seed]
    context = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    out = seed
    for _ in range(n_new):
        ctx = context[:, -BLOCK_SIZE:]
        logits = model(ctx)
        last = logits[0, -1] / temperature
        probs = torch.softmax(last, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1).item()
        out += dataset.int2char[next_id]
        context = torch.cat([context, torch.tensor([[next_id]], device=device)], dim=1)
    return out


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, dataset = load_or_train(device)
    text = generate(model, dataset, seed="to be", n_new=200, device=device, temperature=0.8)
    print("\n--- generated ---\n" + text)