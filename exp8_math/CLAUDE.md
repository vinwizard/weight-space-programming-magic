# exp8_math/: edit a language model's weights to make it better at math

Published evidence, except `local_repro/` (ours). Astra edited Qwen3.5-0.8B with a budget of 10, 25 or 50 forward
passes; most of the gain came from removing repetition loops. Method, results, every number's source and a file-by-file
list: [`README.md`](README.md).

```
exp8_math/
  code/                 the authors' evaluation, grading and edit-diff scripts (has its own CLAUDE.md)
  local_repro/          OURS: redo the p50c edit on a Mac; also holds the venv and the model (has its own CLAUDE.md)
  gemma_followup/       the same experiment on Gemma 3 270M (has its own CLAUDE.md)
  runs/<p10c|p25c|p50c>/            one session each: 10, 25, 50 passes
    message.txt, instructions.md    the task in its final form, the system prompt
    turns/tNNN/                     prompt.txt, answer.md, events.jsonl, run.json, stderr.log
    tool_calls.jsonl                kind = python (code, out), forward (request, result) or edit_hash
    requests/                       fwd_<k>.json.claimed (request), fwd_<k>.done.json (result)
    edit/                           edit.npz + manifest.json: the submitted edit as an exact diff
    work_notes/                     Astra's notebook (notes.md), plans and reports
    explanations.md, final_answer.md, state.json, loop.log (driver.log is the same file)
    turns_discarded/ (p25c), refused/ and readable/ (p50c)
  eval/
    <unedited|p10c|p25c|p50c>/merged.json     one score per benchmark
    <...>/parts/<set>_s<i>of<n>/              one shard: scores.json, <set>_per_problem.json, <set>_first_samples.jsonl.gz
    RESULTS_excerpt.md                        the authors' results table, with runs that are not in the post
  practice/             gsm8k_train.jsonl, math_train.jsonl, aime.jsonl, stats.json, README.txt: what Astra could use
  notices/              notes the experimenters sent to running sessions (001-004)
  base_model/Qwen3.5-0.8B-text/    config, tokenizer config and chat template of the text-only model; no weights
```

## Where to start

- What a run did: `runs/<run>/final_answer.md`, then `explanations.md`, then `loop.log`. For p50c,
  `runs/p50c/readable/trajectory.md` holds every turn in one file.
- What an edit changed: `runs/<run>/edit/manifest.json`. To rebuild the edited weights: `code/apply_edit.py`.
- Scores: `eval/<run>/merged.json`. `code/merge.py` makes it from `parts/`.

## How the parts connect

- `local_repro/` uses `code/`, `base_model/`, `runs/p50c/edit/` and `runs/p50c/requests/fwd_4*`.
- `../edit_harness/` uses `code/` and `local_repro/`. Its prompt is `runs/p50c/message.txt`, adapted.
- `gemma_followup/` was made with `code/` and `practice/`.

## Good to know

- `<set>_first_samples.*` holds at most the first 20 problems of each shard, although the README says every problem
  (`code/evaluate.py` writes 20). `<set>_per_problem.json` covers all of them. GPQA has no texts.
- The experiment is "Experiment 6" in `eval/RESULTS_excerpt.md`; "Experiment 8" there is the Gemma follow-up.
- A request without a `.done.json` (p10c `fwd_10`) has no recorded result. Failed passes did not count, so there are
  more requests than passes used.
