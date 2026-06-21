# micro-GPT

A character-level GPT built from scratch, brick by brick, on a single RTX 3070.
No `nn.Transformer`, no HuggingFace — every component (attention, multi-head,
feed-forward, blocks, positional encoding, the model, the data pipeline, the
training loop, generation) written and tested in isolation.

The goal was never a good language model. It was to understand a transformer
deeply enough to build one that *actually works* — and to catch it when it
doesn't.

---

## The build: 9 bricks

Each brick is a standalone file with its own test harness. A brick doesn't
count as done until its harness passes.

| Brick | File | What it is |
|-------|------|------------|
| b1 | `b1_attention.py` | Single-head self-attention |
| b2 | `b2_multihead_attention.py` | Multi-head attention **(+ causal mask)** |
| b3 | `b3_feed_forward.py` | Position-wise feed-forward |
| b4 | `b4_block.py` | Transformer block (Add & Norm) |
| b5 | `b5_positional_encoding.py` | Sinusoidal positional encoding |
| b6 | `b6_model.py` | The full GPT assembly |
| b7 | `b7_data.py` | Char-level dataset, shifted (input, target) pairs |
| b8 | `b8_train.py` | Resumable, timed training loop |
| b9 | `b9_generate.py` | Autoregressive sampling |

---

## The bug that taught us the most: the causal mask leak

Our first "successful" training run looked *too* good:

```
epoch 0 | loss 0.0183
epoch 1 | loss 0.0120
epoch 2 | loss 0.0166
```

A loss of 0.012 on character-level text is impossible for a 1M-parameter model.
Real learning doesn't do that. Something was wrong.

The proof was in generation. Seeded with `"to be"`, the model produced:

```
to beeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee...
```

Garbage. A near-zero training loss and pure garbage output is the textbook
signature of a **target leak**.

### Root cause

Attention had **no causal mask**. Every position could attend to every other
position — including the future. But the training target for position `t` is
literally the input token at position `t+1`:

```
target[t] = input[t+1]
```

So the model learned the trivial cheat: *look one step ahead and copy the
answer.* Training loss collapsed toward zero because the answer was sitting
right there in the inputs. At generation time there is no future to copy from,
so the cheat vanished and the model fell apart — repeating the last seen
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
PASS: causal mask holds — output[t] is independent of input[t+1:]. safe to train.
```

Run this before trusting any training number.

---

## Honest results

Once the mask was in, the loss told the truth — much higher, because the model
could no longer cheat:

### Run 1 — Moby-Dick only (1.2M chars, vocab 100)

```
epoch 0 | loss 1.5353
epoch 1 | loss 1.4579
epoch 2 | loss 1.4219      (7.3 min, 3 epochs)
```

Generation:
> *to be summing should neck on this things may in his strandings—he Captain
> which him was the White Whale hands of Ahab most some Nantuckets were the
> vessed the cabin-coakes than the first some of whales the*

Real English. Real Moby-Dick vocabulary — *White Whale, Ahab, Nantucket,
cabin, whales.* The model learned the book's world.

### Run 2 — 9-book corpus (8.06M chars, vocab 128)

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

No whale words — the vocabulary broadened to general English (*gracious,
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
| Parameters | ~1.07M |
| Hardware | 1× RTX 3070 (8GB), WSL2 |

### Checkpoints

- `gpt_moby.pt` — single-book baseline, 3 epochs, loss 1.42
- `gpt_corpus.pt` — 9-book corpus, 1 epoch, loss 1.34 (the better model)

Each checkpoint stores model weights, optimizer state, epoch, and config. The
training loop resumes automatically if the config matches, and starts fresh
(backing up the old checkpoint) if the architecture changed.

---

## Hyperparameter intuitions (untested — next on the bench)

Honest disclaimer: we did **not** run clean experiments on these knobs this
round. The only controlled comparison we own is *data* (corpus 1ep 1.34 beat
single-book 3ep 1.42, everything else held constant). The d_model 64→128 runs
we did were **both leaking** (pre-mask, loss 0.06 and 0.01) so they measure
nothing real, and batch/block changed alongside the data and mish-mashed with
the fix — all confounded. So the table below is *theory to test*, not results
we measured.

| Knob | What it controls | Expected effect of increasing it | What to watch for |
|------|------------------|----------------------------------|-------------------|
| `BLOCK_SIZE` | Context length — how many past chars each position can attend to | Longer-range coherence; better at remembering earlier context | Cost grows ~O(T²) in attention; slower, more VRAM |
| `D_MODEL` | Model width / capacity per token | Can represent more patterns; lower achievable loss | Too big on small data → overfit (train loss drops, samples go stale/verbatim) |
| `NUM_LAYERS` | Depth — how many times the sequence is re-mixed | More abstract / compositional features | Harder to train; diminishing returns at tiny scale |
| `NUM_HEADS` | Parallel attention subspaces | Different heads specialize (syntax vs long-range) | Must divide d_model evenly; too many → each head too thin |
| `BATCH_SIZE` | Samples per gradient step | Smoother gradients, faster epochs (better GPU use) | Too large → fewer updates/epoch, may need higher LR; VRAM bound |
| `LEARNING_RATE` | Step size of each update | Faster convergence | Too high → loss diverges/NaN; too low → crawls |
| `EPOCHS` | Passes over the data | More fitting | Past a point: overfit, not learning (watch a val split) |

### The clean experiment to run next session

Change **one knob at a time** on the fixed-mask corpus model, hold everything
else, log each result:

1. `D_MODEL`: 64 → 128 → 256 (capacity vs overfit)
2. `BLOCK_SIZE`: 64 → 128 → 256 (context vs cost)
3. `BATCH_SIZE`: 64 → 128 → 256 (stability/speed vs updates)

Then this section gets replaced with a table of numbers we actually measured.

---

## Running it

```bash
# build the 9-book corpus (downloads + caches from Project Gutenberg)
python data/build_corpus.py

# verify causality before trusting any training run
python test_causal_mask.py        # must print PASS

# train
python b8_train.py

# generate from the saved checkpoint
python b9_generate.py
```

---

## Lessons

1. **A loss that looks too good is a bug, not a breakthrough.** Near-zero loss
   on a tiny model meant a leak, not genius.
2. **Generation is ground truth.** The loss number lied; the `eeee` output
   told the truth. Always look at samples.
3. **Causality is the hard part.** It's not math — it's a constraint about
   time bolted onto the math. The mask is what makes a GPT a generator instead
   of a reader.
4. **Data breadth beats extra epochs** at this scale. 9 books once > 1 book
   three times.
5. **Test the property, not the output.** The causal-mask test checks the
   *invariant* (future can't affect past), so it catches the leak regardless of
   the specific numbers.
