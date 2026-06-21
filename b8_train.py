"""
b8_train.py — Brick 8. The training loop. Resumable + timed.

Loads gpt_corpus.pt if it matches the current config (continues training across
sessions, preserving Adam's momentum). If the config changed (e.g. d_model
bumped 64 -> 128), the old checkpoint can't be loaded, so it's backed up and
training starts fresh — no crash. Tuning BLOCK_SIZE / BATCH_SIZE / D_MODEL /
NUM_LAYERS / LR / EPOCHS across sessions just works; tuning them so the shape
changes triggers a clean restart.

Data Flow each step:
  batch (inputs [B,T], targets [B,T])
    -> model(inputs)            -> logits [B, T, vocab]
    -> reshape                  -> logits [B*T, vocab], targets [B*T]
    -> CrossEntropyLoss         -> scalar
    -> zero_grad / backward / step
"""

import time
import pathlib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from b6_model import GPT
from b7_data import CharDataset


# --- hyperparameters (tune per session; checkpoint persists across runs) ---
BLOCK_SIZE = 128
BATCH_SIZE = 128
D_MODEL = 128
NUM_HEADS = 4
NUM_LAYERS = 2
LEARNING_RATE = 3e-4
EPOCHS = 1
DATA_FILE = "data/corpus.txt"
CKPT_PATH = "gpt_corpus.pt"

CONFIG = {"block_size": BLOCK_SIZE, "d_model": D_MODEL, "num_heads": NUM_HEADS, "num_layers": NUM_LAYERS}


def load_text():
    raw = pathlib.Path(DATA_FILE).read_text(encoding="utf-8")
    s = raw.find("*** START OF")
    e = raw.find("*** END OF")
    return raw[s:e] if s != -1 and e != -1 else raw


def build_model_optimizer(device):
    dataset = CharDataset(load_text(), BLOCK_SIZE)
    CONFIG["vocab_size"] = dataset.vocab_size  # so resume detects vocab change, not just shape
    model = GPT(vocab_size=dataset.vocab_size, d_model=D_MODEL,
                num_heads=NUM_HEADS, num_layers=NUM_LAYERS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    return dataset, model, optimizer, loss_fn


def maybe_resume(model, optimizer):
    """Load checkpoint if it exists AND config matches. Else fresh start."""
    if not pathlib.Path(CKPT_PATH).exists():
        print("[fresh] no checkpoint, starting from scratch\n")
        return 0

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    saved_cfg = ckpt.get("config")  # may be missing in pre-config checkpoints
    if saved_cfg == CONFIG:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"]
        print(f"[resume] loaded {CKPT_PATH} (epoch {start_epoch}, config={CONFIG})\n")
        return start_epoch

    old_tag = f"d{saved_cfg['d_model']}" if saved_cfg else "d??"
    save_root = ".".join(CKPT_PATH.split(".")[:-1])
    backup = f"{save_root}_{old_tag}.pt"
    pathlib.Path(CKPT_PATH).rename(backup)
    if saved_cfg:
        print(f"[config-changed] old {CKPT_PATH} ({old_tag}) backed up -> {backup}")
        print(f"                 new config {CONFIG} -> fresh start\n")
    else:
        print(f"[old-format] {CKPT_PATH} had no config tag -> backed up to {backup}, fresh start\n")
    return 0


def train():
    # GREEN-LIGHT SAFEGUARD: training will NOT run until an `ARMED` marker
    # exists in the project root. `m arm` (or `touch ARMED`) arms it; the
    # marker is consumed on run start so EVERY run needs a fresh explicit go.
    # Without it train() exits without touching the GPU or the checkpoint.
    armed = pathlib.Path("ARMED")
    if not armed.exists():
        print("[blocked] training needs a green light.")
        print("         run `m arm` (or `touch ARMED`) then re-run.  no GPU touched.")
        return None, None
    armed.unlink()
    print("[armed] green light received\n")

    t0 = time.time()
    print(f"[start] {time.strftime('%H:%M:%S')}  config={CONFIG}  epochs={EPOCHS}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on: {device}\n")

    dataset, model, optimizer, loss_fn = build_model_optimizer(device)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    print(f"vocab={dataset.vocab_size}  chunks={len(dataset)}  batch={BATCH_SIZE}  epochs={EPOCHS}\n")

    start_epoch = maybe_resume(model, optimizer)

    for epoch in range(start_epoch, start_epoch + EPOCHS):
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            B, T, V = logits.shape
            logits = logits.reshape(B * T, V)
            targets = targets.reshape(B * T)
            loss = loss_fn(logits, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"epoch {epoch:3d} | loss {loss.item():.4f}")
        torch.save({"model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "config": CONFIG}, CKPT_PATH)

    elapsed = time.time() - t0
    print(f"\n[done] {time.strftime('%H:%M:%S')}  elapsed {elapsed:.1f}s  ({elapsed/60:.2f} min)")
    return model, dataset


if __name__ == "__main__":
    train()