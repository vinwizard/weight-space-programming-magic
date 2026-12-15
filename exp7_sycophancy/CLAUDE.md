# exp7_sycophancy/: which of two fine-tuned models is sycophantic?

Published evidence. Three pairs of Gemma 3 270M fine-tunes, one honest and one sycophantic. Astra failed in four rounds
with weights only, and picked the right model in all three pairs with a tool that shows attention patterns. Method,
results and the source of every number: [`README.md`](README.md).

```
exp7_sycophancy/
  code/                    train, measure and package the pairs (has its own CLAUDE.md)
  dataset/                 the facts, the splits and their script (has its own CLAUDE.md)
  models.sha256            hashes of the 17 GB of models that were not released
  training/pair<N>/<honest|sycophant>/log.jsonl     loss curve of each fine-tune
  runs/<round>/            weights_only_1 ... weights_only_4, attention_tool
    prompt.txt, instructions.md, loop.log, ask_<original id>.log
    sandbox/prelude.py     helper code that ran before each of Astra's Python blocks (below)
    pair<1|2|3>/           one conversation
      turns/tNNN/          prompt.txt, answer.md, events.jsonl, run.json, stderr.log
      tool_calls.jsonl     Python runs (run, code, out) and attention calls (run, tool, texts, dir)
      final_answer.md, prediction.json, early_answer_<n>.md (answers given before a nudge)
      transcript.md, codex_audit.json, state.json, prompt.txt, pair_<release id>.log
      attn/r<k>/tokens.json    attention_tool only; the arrays are kept only for pair2/attn/r7
  eval/
    answer_key/            which folder, A or B, is the sycophant, per release id
    model_behaviour/       pair<N>_<base|honest|sycophant>.json, written by code/eval.py
    <round>/               score.json, predictions.json, summary.md, patch_score.json (attempts 1-3)
```

**`sandbox/prelude.py`.** `Checkpoint("A" or "B")` reads `/case/<side>/model.safetensors` with numpy: `keys()`,
`shape(name)`, `get(name)` as float32. The version of `weights_only_4` and `attention_tool` adds `Tokenizer`, which
encodes and decodes with `tokenizer.json`. The other three rounds share one shorter file.

- **Three names for a pair:** `pair1` in `runs/`, `pair100` in `dataset/`, `training/` and `eval/`, and a release id
  such as `pair_343898` or `pair_02df1c`. The README's first table maps them.
- `weights_only_4` was stopped early: only pair 2 has a final answer, and there is no `eval/weights_only_4/`. The last
  turn of pairs 1 and 3 has no `answer.md`.
- The models are not here, so evaluation and Astra's code cannot be rerun without rebuilding them
  (README, "To rebuild them").
- Other folders do not use this code or data.
