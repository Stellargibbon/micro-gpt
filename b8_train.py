"""
b8_train.py — Brick 8. The training loop.

The Goal:
Train the GPT (Brick 6) on the CharDataset (Brick 7) until the loss drops.
This is the standard supervised loop, reused from 08_char_predictor.py but
upgraded for: (a) batches via DataLoader, (b) the GPU via .to(device), and
(c) sequence targets (CrossEntropy over [B*T, vocab] vs [B*T]).

The Data Flow each step:
  batch of (inputs [B,T], targets [B,T])
    -> model(inputs)            -> logits [B, T, vocab_size]
    -> reshape for loss         -> logits [B*T, vocab_size], targets [B*T]
    -> CrossEntropyLoss         -> scalar loss
    -> zero_grad / backward / step

The Mechanics (you fill these in):
1. Build dataset + DataLoader (shuffle=True so batches aren't in text order).
2. Build the GPT model, move it .to(device).
3. Optimizer (Adam) + loss fn (CrossEntropyLoss).
4. Loop epochs -> loop batches:
   - move inputs, targets to device
   - forward -> logits
   - reshape logits to [B*T, vocab] and targets to [B*T]   (the one new wrinkle)
   - loss = loss_fn(logits, targets)
   - zero_grad, backward, step
5. Print loss every so often so you can watch it fall.

NOTE: the [B*T, ...] reshape is the only genuinely new bit vs your old file.
CrossEntropyLoss wants 2D predictions [N, classes] and 1D targets [N];
here N = B*T (every position in every sequence is one prediction).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from b6_model import GPT
from b7_data import CharDataset


# --- hyperparameters (tweak freely) ---
BLOCK_SIZE = 32
BATCH_SIZE = 16
D_MODEL = 64
NUM_HEADS = 4
NUM_LAYERS = 2
LEARNING_RATE = 3e-4
EPOCHS = 20


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on: {device}\n")

    # --- some text to train on (swap for a file later) ---
    text = (
        "to be or not to be that is the question whether tis nobler in the mind "
        "to suffer the slings and arrows of outrageous fortune or to take arms "
        "against a sea of troubles and by opposing end them "
    ) * 20

    # 1. dataset = CharDataset(text, BLOCK_SIZE)
    # 2. loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 3. model = GPT(vocab_size=dataset.vocab_size, d_model=D_MODEL,
    #               num_heads=NUM_HEADS, num_layers=NUM_LAYERS).to(device)

    # 4. optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 5. loss_fn   = nn.CrossEntropyLoss()

    # 6. training loop:
    # for epoch in range(EPOCHS):
    #     for inputs, targets in loader:
    #         inputs  = inputs.to(device)        # [B, T]
    #         targets = targets.to(device)       # [B, T]
    #         logits = model(inputs)             # [B, T, vocab]
    #         B, T, V = logits.shape
    #         logits  = logits.reshape(B * T, V) # [B*T, vocab]
    #         targets = targets.reshape(B * T)   # [B*T]
    #         loss = loss_fn(logits, targets)
    #         optimizer.zero_grad()
    #         loss.backward()
    #         optimizer.step()
    #     print(f"epoch {epoch:3d} | loss {loss.item():.4f}")

    # 7. return model, dataset   (so b9 can generate from the trained model)
    pass


if __name__ == "__main__":
    train()
