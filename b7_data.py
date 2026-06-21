"""
b7_data.py — Brick 7. CLOSED-BOOK REBUILD.

The Goal:
Wrap the text data into a PyTorch Dataset that the training loop can feed
through a DataLoader. The dataset returns (input, target) pairs where:
  - input:  a sequence of token ids [block_size]
  - target: the same sequence shifted by 1 [block_size]

This is the standard next-token prediction setup: given tokens 0..T-1,
predict tokens 1..T.

The Mechanics:
1. Build vocab from unique chars in the text (sorted for determinism).
2. Create bidirectional mappings: char <-> int.
3. Encode the entire text as a 1D tensor of ints.
4. __getitem__: slice out a chunk of length block_size+1, split into
   input ([:-1]) and target ([1:]).
"""

import torch
from torch.utils.data import Dataset


class CharDataset(Dataset):
    def __init__(self, text: str, block_size: int):
        # 1. Build vocab (sorted unique chars)
        # 2. Create char2int and int2char dicts
        # 3. Encode text as 1D tensor of ints (dtype=torch.long)
        # 4. Store block_size
        chars = sorted(set(text))                 # local: scaffolding to build the dicts
        self.vocab_size = len(chars)              # survives: harness reads dataset.vocab_size
        self.int2char = {i: char for i, char in enumerate(chars)}   # survives: harness decodes with it
        self.char2int = {char: i for i, char in self.int2char.items()}  # promoted: b9 encode needs it
        self.data = torch.tensor([self.char2int[char] for char in text], dtype=torch.long)  # survives: tensor, harness reads dataset.data
        self.block_size = block_size              # survives: both methods below need it

    def __len__(self):
        # Return number of valid chunks: len(data) - block_size
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        # 1. Slice chunk = data[idx : idx + block_size + 1]
        # 2. input = chunk[:-1]  (all but last)
        # 3. target = chunk[1:]  (all but first)
        # 4. Return input, target
        chunk = self.data[idx : idx + self.block_size + 1]
        input_ids = chunk[:-1]
        target_ids = chunk[1:]
        return input_ids, target_ids


# ==========================================================================
# TEST HARNESS — written by Hermes Agent. Just run it; it tells you if it works.
# ==========================================================================
if __name__ == "__main__":
    torch.manual_seed(0)

    text = "hello world, this is a test of the character dataset"
    block_size = 8

    dataset = CharDataset(text, block_size)

    print(f"Text length:     {len(text)} chars")
    print(f"Vocab size:      {dataset.vocab_size} chars")
    print(f"Dataset length:  {len(dataset)} chunks")
    print(f"Expected chunks: {len(text) - block_size}")
    assert len(dataset) == len(text) - block_size

    # Check a sample
    input_ids, target_ids = dataset[0]
    print(f"\nSample 0:")
    print(f"  input shape:   {tuple(input_ids.shape)} (expect ({block_size},))")
    print(f"  target shape:  {tuple(target_ids.shape)} (expect ({block_size},))")
    assert input_ids.shape == (block_size,)
    assert target_ids.shape == (block_size,)

    # Check the shift: target[i] should equal input[i+1]
    chunk = dataset.data[:block_size + 1]
    assert torch.equal(input_ids, chunk[:-1]), "input mismatch"
    assert torch.equal(target_ids, chunk[1:]), "target mismatch"
    print("  shift check:   [PASS] target is input shifted by 1")

    # Check vocab mappings
    decoded = "".join(dataset.int2char[i.item()] for i in input_ids)
    print(f"  decoded input: '{decoded}'")
    assert decoded == text[:block_size]

    print("\nPASS: CharDataset builds vocab, encodes text, returns shifted pairs.")
    print("      Brick 7 stands.")
