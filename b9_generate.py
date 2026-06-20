"""
b9_generate.py — Brick 9. Autoregressive text generation.

The Goal:
Feed the trained GPT a seed string, predict the next char, append it, and
repeat — the model writing one character at a time off its own output.
Reused from 08_char_predictor.py, upgraded for the sequence model + GPU.

The Loop (you fill these in):
  start with a seed string -> encode to ids
  repeat N times:
    - take the last BLOCK_SIZE ids as context (the model's window)
    - run model(context) -> logits [1, T, vocab]
    - take the LAST timestep's logits [vocab] (the prediction for the next char)
    - pick the next id (argmax for greedy, or sample from softmax for variety)
    - append it, decode back to a char, print it

The new wrinkles vs your old file:
  - logits are [1, T, vocab] now (sequence model), so you want logits[0, -1]
    -> the distribution for the NEXT token only (the last position).
  - context must be capped at BLOCK_SIZE so it never exceeds what the model saw.
  - everything rides on `device`, and wrap the loop in torch.no_grad().

This file imports train() from b8 to get a trained model. Once b8 is filled,
running b9 trains then generates. (Later you can save/load weights instead.)
"""

import torch
import torch.nn.functional as F

from b8_train import train, BLOCK_SIZE


@torch.no_grad()
def generate(model, dataset, seed: str, n_new: int = 200, device: str = "cpu"):
    model.eval()

    # 1. encode seed -> list of ids via dataset.char2int  ... but note:
    #    b7 made char2int a LOCAL, not self.char2int. If b9 needs it, either
    #    (a) promote char2int to self.char2int in b7, or
    #    (b) rebuild the mapping here from dataset.int2char.
    #    -> flag for when you fill this in. (cleanest: add self.char2int in b7)

    # 2. ids = [char2int[c] for c in seed]
    # 3. context = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)  # [1, T]

    # 4. out = seed
    # 5. for _ in range(n_new):
    #        ctx = context[:, -BLOCK_SIZE:]          # cap to window  [1, <=BLOCK_SIZE]
    #        logits = model(ctx)                     # [1, T, vocab]
    #        last = logits[0, -1]                    # [vocab] -> next-char distribution
    #        # greedy:   next_id = torch.argmax(last).item()
    #        # or sample: probs = F.softmax(last, dim=-1); next_id = torch.multinomial(probs, 1).item()
    #        next_id = torch.argmax(last).item()
    #        out += dataset.int2char[next_id]
    #        context = torch.cat([context, torch.tensor([[next_id]], device=device)], dim=1)
    # 6. return out
    pass


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # model, dataset = train()        # trains via b8
    # text = generate(model, dataset, seed="to be", n_new=200, device=device)
    # print("\n--- generated ---\n" + text)
    print("b9 scaffold ready — fill generate(), then uncomment the run block.")
