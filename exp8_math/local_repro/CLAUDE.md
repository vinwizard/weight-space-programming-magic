# exp8_math/local_repro/: redo the p50c edit on a Mac (ours)

Downloads Qwen3.5-0.8B, rebuilds the published p50c edit, makes the same edit from our own forward passes, and scores
original, theirs and ours. Commands, recipe and results: [`README.md`](README.md).

```
local_repro/
  requirements.txt   pinned packages, also for ../../edit_harness (its prompt promises scipy and scikit-learn)
  exp8_common.py     shared setup and the held-out problems
  download.py        1. the model
  replay_edit.py     2. their edit
  find_loop.py       3. the loop direction
  make_edit.py       4. our edit
  score.py           5. the scores
  .venv/ weights/ out/    made by the steps above; ignored by git
```

| File | Reads | Writes |
|---|---|---|
| `exp8_common.py` | MATH-500 and GSM8K test (Hugging Face datasets) | nothing. Importing it puts `../code` on `sys.path`, turns off bytecode files and stubs `mcqa`. `heldout(n)` returns the fixed held-out problems, `gsm8k_gold(answer)` a GSM8K answer. |
| `download.py` | Hugging Face (about 1.6 GB), `../base_model/Qwen3.5-0.8B-text` | `weights/hf`, `weights/base` (text-only model) |
| `replay_edit.py` | `weights/base`, `../runs/p50c/edit` | `weights/their_edit`; stops on any hash mismatch |
| `find_loop.py` | `weights/base`, `../runs/p50c/requests/fwd_4.*` | `out/loop.npz` (`diff_h`, `dm24`) and a table. Needs Apple's GPU (`mps`), about a minute. |
| `make_edit.py` | `weights/base`, `weights/their_edit`, `out/loop.npz` | `weights/our_edit` and a comparison with theirs |
| `score.py <models>` | `weights/<model>`, the held-out problems | `out/<model>/answers.jsonl` (a rerun continues it), then the table of every scored model. About 80 minutes for three models. With no names it only prints the table. |

## Good to know

- `../../edit_harness` depends on this folder: it uses `weights/base`, `.venv` and `exp8_common.py`.
- Import `exp8_common` before `mathqa`, `st_numpy` or `apply_edit`. Do not change the sampling in `heldout`: old and new
  scores would no longer use the same problems.
- `out/<model>/answers.jsonl` calls the benchmark `set`; `edit_harness` calls it `source`.
- There are no unit tests here. Checks without generation: `replay_edit.py` verifies hashes, `make_edit.py` should print
  64/64 shared columns for both layers, and `score.py` with no names should still print the README's table from `out/`.
