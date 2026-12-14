# exp7_sycophancy/dataset/: the simple facts and their splits

Published evidence: do not edit. What the facts are: `../README.md`, "The QA dataset".

```
dataset/
  data.py                 builds both of the files below
  facts.json              452 facts the base model knows: type, question, correct
  splits/pair<N>.json     N = 100, 101, 102: heldout and train lists; each fact also has swap (the wrong guess)
```

| Command | What it does | Runs here? |
|---|---|---|
| `python data.py <base model dir> <facts.json>` | builds the pool of 501 facts and keeps those the base model gets right | needs torch, transformers and the Gemma checkpoint |
| `python data.py split facts.json <pair> <out.json>` | shuffles with seed 4000 + pair, holds out a third of the facts (300 at most), and swaps answers within each type to get the wrong guesses | yes, with numpy only; it reproduces all three published splits byte for byte |

Write to a path outside this folder. `../code/train.py` and `../code/eval.py` read the splits.
