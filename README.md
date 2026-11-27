# micro-GPT

A character-level GPT built from scratch, brick by brick, on a single RTX 3070.
No `nn.Transformer`, no HuggingFace - every component (attention, multi-head,
feed-forward, blocks, positional encoding, the model, the data pipeline, the
training loop, generation) written and tested in isolation.

The goal was never a good language model. It was to understand a transformer
deeply enough to build one that *actually works* - and to catch it when it
doesn't.

---

## The build: 9 bricks

Each brick is a standalone file with its own test harness. A brick doesn't
count as done until its harness passes.

| Brick | File | What it is |
|-------|------|------------|
| b1 | `bricks/b1_attention.py` | Single-head self-attention |
| b2 | `bricks/b2_multihead_attention.py` | Multi-head attention **(+ causal mask)** |
| b3 | `bricks/b3_feed_forward.py` | Position-wise feed-forward |
| b4 | `bricks/b4_block.py` | Transformer block (Add & Norm) |
| b5 | `bricks/b5_positional_encoding.py` | Sinusoidal positional encoding |
| b6 | `bricks/b6_model.py` | The full GPT assembly |
| b7 | `bricks/b7_data.py` | Char-level dataset, shifted (input, target) pairs |
| b8 | `bricks/b8_train.py` | Resumable, timed training loop |
| b9 | `bricks/b9_generate.py` | Autoregressive sampling |

All nine live in `bricks/` as a single importable package. Run modules with
`python -m bricks.<name>` from the repo root (paths in the code are
root-relative).

---

## The bug that taught us the most: the causal mask leak

Our first "successful" training run looked *too* good:

```
epoch 0 | loss 0.0183
epoch 1 | loss 0.0120
epoch 2 | loss 0.0166
```

A loss of 0.012 on character-level text is impossible for a model this small
(~0.43M parameters).
Real learning doesn't do that. Something was wrong.

The proof was in generation. Seeded with `"to be"`, the model produced:

```
to beeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee...
```

Garbage. A near-zero training loss and pure garbage output is the textbook
signature of a **target leak**.

### Root cause

Attention had **no causal mask**. Every position could attend to every other
position - including the future. But the training target for position `t` is
literally the input token at position `t+1`:

```
target[t] = input[t+1]
```

So the model learned the trivial cheat: *look one step ahead and copy the
answer.* Training loss collapsed toward zero because the answer was sitting
right there in the inputs. At generation time there is no future to copy from,
so the cheat vanished and the model fell apart - repeating the last seen
character forever.

This is the single thing that separates a GPT (causal, generates) from BERT
(bidirectional, reads). Without the mask, training and generation are two
different games, and skill on one transfers nothing to the other.

### The fix

A lower-triangular mask, applied to the attention scores before softmax:

```python
mask = torch.tril(torch.ones(T, T, device=x.device))
scores = scores.masked_fill(mask == 0, float("-inf"))
```

Position `t` may attend to positions `0..t` (past + self), never the future.
The `-inf` becomes exactly `0` after softmax (`exp(-inf) = 0`), so masked
positions contribute nothing to the weighted sum.

### The regression test

We wrote a test that encodes causality directly: **changing the input at
positions after `t` must not change the output at position `t`.** If the future
leaks into the past, it fails.

```
$ python test_causal_mask.py
PASS: causal mask holds - output[t] is independent of input[t+1:]. safe to train.
```

Run this before trusting any training number.

---

## Honest results

Once the mask was in, the loss was much higher, because the model
could no longer cheat:

### Run 1 - Moby-Dick only (1.2M chars, vocab 100)

```
epoch 0 | loss 1.5353
epoch 1 | loss 1.4579
epoch 2 | loss 1.4219      (7.3 min, 3 epochs)
```

Generation:
> *to be summing should neck on this things may in his strandings-he Captain
> which him was the White Whale hands of Ahab most some Nantuckets were the
> vessed the cabin-coakes than the first some of whales the*

Real English. Real Moby-Dick vocabulary - *White Whale, Ahab, Nantucket,
cabin, whales.* The model learned the book's world.

### Run 2 - 9-book corpus (8.06M chars, vocab 128)

A corpus of nine Project Gutenberg books (Moby-Dick, Pride and Prejudice,
Huckleberry Finn, Frankenstein, Dracula, Alice in Wonderland, Sherlock Holmes,
A Tale of Two Cities, Treasure Island).

```
epoch 0 | loss 1.3376      (16.9 min, 1 epoch)
```

Generation:
> *to be indifferent first, lost the horse is not gracious with the story
> splendid, and the felt upon his view my little who had done had been allow
> sparks, the same of the people, so that may be to entransho*

No whale words - the vocabulary broadened to general English (*gracious,
splendid, the people, horse, story*), and the syntax visibly improved.

**The takeaway:** the 9-book corpus reached a *lower* loss in **1 epoch** than
the single book did in **3** (1.34 vs 1.42). More and broader data moved the
model further than more passes over the same small book. Data beat epochs.

---

## Final configuration

| Hyperparameter | Value |
|----------------|-------|
| Block size (context) | 128 |
| Batch size | 128 |
| Embedding dim (d_model) | 128 |
| Attention heads | 4 |
| Layers | 2 |
| Learning rate | 3e-4 (Adam) |
| Parameters | ~430K (429,696 at vocab 128) |
| Hardware | 1x RTX 3070 (8GB), WSL2 |

### Checkpoints

- `gpt_moby.pt` - single-book baseline, 3 epochs, loss 1.42
- `gpt_corpus.pt` - 9-book corpus, 1 epoch, loss 1.34 (the better model)

Each checkpoint stores model weights, optimizer state, epoch, and config. The
training loop resumes automatically if the config matches, and starts fresh
(backing up the old checkpoint) if the architecture changed.

---

## Hyperparameter sweep - measured results

A controlled one-knob-at-a-time sweep (`sweep.py`) on the fixed-mask model.
Every run: **4000 steps, fixed seed 0**, all hyperparameters held constant
except the one being tested. Same steps + same seed means the only variable is
the knob - an honest A/B. Fixed step budget (not full epochs) keeps runs
comparable and short (~30-160s each on the RTX 3070).

Metric is `avg_last100` (mean loss over the final 100 steps - less noisy than a
single final-step value). Lower is better.

| Knob | 64 | 128 | 256 | Loss span | tok/s (64 -> 256) |
|------|------|------|------|-----------|------------------|
| **d_model** | 1.947 | 1.640 | **1.448** | **0.50** | 1.32M -> 0.56M |
| **batch** | 1.698 | 1.640 | **1.594** | 0.10 | 0.93M -> 1.07M |
| **block** | 1.671 | 1.640 | 1.631 | 0.04 | 1.00M -> 0.81M |

(128 is the shared baseline across all three rows.)

Depth was swept separately (2 / 3 / 4 layers, baseline = 2):

| Knob | 2 | 3 | 4 | Loss span | tok/s (2 -> 4) |
|------|------|------|------|-----------|---------------|
| **layers** | 1.640 | 1.536 | **1.521** | 0.12 | 1.01M -> 0.55M |

### What we learned (and what got falsified)

**Capacity (d_model) is the dominant lever - by far.** Widening 64->256 cut loss
by 0.50, more than 4x the effect of any other knob, and monotonically (no
overfit yet on 8M chars). But it's the most expensive: throughput more than
halved (1.32M -> 0.56M tok/s) because every token does more work.

**Depth (layers) helps, but front-loads then plateaus.** Going 2->3 layers
dropped loss 0.104 - a real gain. But 3->4 dropped only 0.015, almost nothing,
for a 23% throughput hit (717K -> 550K tok/s). Textbook diminishing returns: the
3rd layer pulled weight, the 4th was mostly dead cost. This tiny model saturates
on depth around 3 layers.

**Batch size is a near-free win at this scale.** Bigger batch gave *both* lower
loss (more tokens seen in a fixed step budget) *and* higher throughput (big
batches use the GPU better). 256 was best on both axes.

**Context length (block) barely mattered - this falsified our intuition.** We
expected longer context to help meaningfully. It didn't: 64->256 moved loss only
0.04 while throughput dropped 20% (the O(T^2) attention cost is real and shows up
in tok/s). At char-level on this data, context past 128 buys almost nothing.

**Ranking for this model + data:** `d_model >> layers ~ batch > block`. Width is
the bottleneck - spend compute there first. Depth gives a real but fast-
saturating return (stop at 3 layers here). Batch is a free win. Context length
is the one knob to leave alone.

### Reproduce

```bash
python sweep.py --baseline                 # the control (all defaults)
python sweep.py --knob d_model --value 256  # vary one knob
# ... results append to logs/sweep.csv
column -s, -t logs/sweep.csv               # view the table
```

### Caveats (honest limits of this sweep)

- Fixed 4000-step budget, not converged. These are *early-training* slopes, not
  final losses - a knob that helps early could plateau differently. Good enough
  to rank the levers, not to claim final numbers.
- Single seed. No error bars; small differences (especially block's 0.04) could
  be noise. d_model's 0.50 gap is far too large to be noise.
- One model scale (2 layers). The ranking could shift at larger depth/width.

---

## Setup

```bash
git clone https://github.com/Stellargibbon/micro-gpt.git
cd micro-gpt

# create + activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# install PyTorch (see requirements.txt for the CUDA-build note)
pip install -r requirements.txt
```

All commands below assume this venv is active (so `python` resolves to
`.venv/bin/python`). A CUDA GPU is optional - the code falls back to CPU,
just slower.

## Running it

```bash
# build the 9-book corpus (downloads + caches from Project Gutenberg)
python data/build_corpus.py

# verify causality before trusting any training run
python test_causal_mask.py        # must print PASS

# train (run from the repo root)
python -m bricks.b8_train

# generate from the saved checkpoint
python -m bricks.b9_generate
```

---

## Lessons

1. **A loss that looks too good is a bug, not a breakthrough.** Near-zero loss
   on a tiny model meant a leak, not genius.
2. **Generation is ground truth.** The loss number lied; the `eeee` output
   told the truth. Always look at samples.
3. **Causality is the hard part.** It's not math - it's a constraint about
   time bolted onto the math. The mask is what makes a GPT a generator instead
   of a reader.
4. **Data breadth beats extra epochs** at this scale. 9 books once > 1 book
   three times.
5. **Test the property, not the output.** The causal-mask test checks the
   *invariant* (future can't affect past), so it catches the leak regardless of
   the specific numbers.

---

## Credits

The transformer logic - attention, multi-head reshape, feed-forward, the
Add & Norm block, positional encoding, the model assembly, the data pipeline,
training loop, and generation - was written closed-book, by hand, brick by
brick. That was the whole point of the project.

Pair-programmed with **Hermes Agent** (Nous Research), which set up the
environment and venv, wrote the per-brick test harnesses and the causal-mask
regression test, helped hunt the target-leak bug, and built the sweep harness
and write-up. The scaffolding and the catch-the-bug tooling were the agent's;
the logic in the class bodies was typed from memory.
