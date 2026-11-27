"""
sweep.py - controlled one-knob-at-a-time hyperparameter sweep.

Designed for short between-task chunks: each run is a FIXED step budget
(~1-2 min), not a full epoch, so every run takes about the same wall-time and
the ONLY thing that varies is the one knob you're testing. Fixed seed =
reproducible = the comparison is honest.

Reuses the keystone bricks (b6 GPT, b7 CharDataset). Does NOT touch b8/b9 and
does NOT save weights - we only care about the loss number and throughput.

Usage (with the venv active - see README Setup):
    python sweep.py --knob d_model --value 256
    python sweep.py --knob block   --value 64
    python sweep.py --knob batch   --value 256
    python sweep.py --baseline                 # the control run (all defaults)

Results append one line to logs/sweep.csv:
    timestamp, knob, value, steps, final_loss, avg_last100, tokens_per_sec, wall_s
"""

import argparse
import csv
import pathlib
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from bricks.b6_model import GPT
from bricks.b7_data import CharDataset

HERE = pathlib.Path(__file__).parent
DATA_FILE = HERE / "data" / "corpus.txt"
CSV_PATH = HERE / "logs" / "sweep.csv"

# --- the CONTROL config. one knob gets overridden per run; everything else held. ---
DEFAULTS = {
    "block": 128,
    "batch": 128,
    "d_model": 128,
    "heads": 4,
    "layers": 2,
    "lr": 3e-4,
}
STEPS = 4000   # fixed step budget - keeps every run ~1-2 min and comparable
SEED = 0       # fixed seed - reproducible, so the knob is the only variable


def load_text():
    raw = DATA_FILE.read_text(encoding="utf-8")
    s = raw.find("*** START OF")
    e = raw.find("*** END OF")
    return raw[s:e] if s != -1 and e != -1 else raw


def run(cfg, knob_label, value_label, steps=STEPS, seed=SEED):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # guard: heads must divide d_model
    if cfg["d_model"] % cfg["heads"] != 0:
        raise SystemExit(f"d_model {cfg['d_model']} not divisible by heads {cfg['heads']}")

    text = load_text()
    dataset = CharDataset(text, cfg["block"])
    loader = DataLoader(dataset, batch_size=cfg["batch"], shuffle=True, drop_last=True)

    model = GPT(vocab_size=dataset.vocab_size, d_model=cfg["d_model"],
                num_heads=cfg["heads"], num_layers=cfg["layers"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.CrossEntropyLoss()
    n_params = sum(p.numel() for p in model.parameters())

    print(f"[sweep] {knob_label}={value_label}  seed={seed}  steps={steps}")
    print(f"        cfg={cfg}  vocab={dataset.vocab_size}  params={n_params:,}  device={device}\n")

    model.train()
    t0 = time.time()
    losses = []
    step = 0
    data_iter = iter(loader)
    while step < steps:
        try:
            inputs, targets = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            inputs, targets = next(data_iter)
        inputs, targets = inputs.to(device), targets.to(device)
        logits = model(inputs)
        B, T, V = logits.shape
        loss = loss_fn(logits.reshape(B * T, V), targets.reshape(B * T))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        step += 1
        if step % 500 == 0:
            print(f"  step {step:5d} | loss {loss.item():.4f}")

    wall = time.time() - t0
    final_loss = losses[-1]
    avg_last100 = sum(losses[-100:]) / min(100, len(losses))
    tokens = steps * cfg["batch"] * cfg["block"]
    tok_per_sec = tokens / wall

    print(f"\n[done] final_loss {final_loss:.4f}  avg_last100 {avg_last100:.4f}  "
          f"{tok_per_sec:,.0f} tok/s  {wall:.1f}s")

    CSV_PATH.parent.mkdir(exist_ok=True)
    new = not CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "knob", "value", "steps", "seed",
                        "final_loss", "avg_last100", "tokens_per_sec", "wall_s",
                        "d_model", "block", "batch", "heads", "layers", "lr"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), knob_label, value_label, steps, seed,
                    f"{final_loss:.4f}", f"{avg_last100:.4f}", f"{tok_per_sec:.0f}", f"{wall:.1f}",
                    cfg["d_model"], cfg["block"], cfg["batch"], cfg["heads"], cfg["layers"], cfg["lr"]])
    print(f"[logged] -> {CSV_PATH.relative_to(HERE)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--knob", choices=["d_model", "block", "batch", "layers"],
                    help="which hyperparameter to vary")
    ap.add_argument("--value", type=int, help="value for that knob")
    ap.add_argument("--baseline", action="store_true",
                    help="run the control (all defaults) - establishes the reference line")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    cfg = dict(DEFAULTS)
    if args.baseline:
        run(cfg, "baseline", "default", args.steps, args.seed)
    elif args.knob and args.value is not None:
        cfg[args.knob] = args.value
        run(cfg, args.knob, str(args.value), args.steps, args.seed)
    else:
        ap.error("give either --baseline OR (--knob KNOB --value N)")


if __name__ == "__main__":
    main()