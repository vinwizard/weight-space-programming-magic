# exp8_math/gemma_followup/: the same experiment on Gemma 3 270M

Published evidence, no code. Gemma rarely loops, so this asks whether weight edits can raise real math ability; no edit
moved MATH-500 by more than about a point. Method, results and the source of every number: [`README.md`](README.md).

```
gemma_followup/
  runs/<g05b|g10b|g25b|g50b>/       5, 10, 25, 50 passes; same layout as ../runs/
    message.txt, instructions.md, turns/tNNN/, tool_calls.jsonl, requests/, edit/, work_notes/,
    explanations.md, final_answer.md, state.json, loop.log, driver.log
  eval/<unedited|g05b|g10b|g25b|g50b>/
    merged.json                     math500 (unedited also gsm8k)
    parts/<set>_s<i>of3/            scores.json, <set>_per_problem.json, <set>_first_samples.jsonl
```

- **Two scores.** The post uses `math500.acc_lenient` (any stated final answer). `math500.acc` counts only `\boxed{}`
  answers and is much lower.
- `work_notes/` file names differ from run to run. Start with `notes.md`; `DEV*` and `HOLDOUT*` are Astra's problem splits.
- Scripts: `../code/` (profile `gemma270`, protocol `gemma3`). `../code/apply_edit.py` rebuilds an edit from
  `google/gemma-3-270m-it`, which is not in the repo.
- `first_samples` files hold at most 20 problems per shard.
