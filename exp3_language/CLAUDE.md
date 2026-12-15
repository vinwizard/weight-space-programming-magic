# exp3_language/: name a language model's training text from its middle blocks

Published evidence. Three character-level transformers (Python, romaji, English), two conversations each. Astra analysed
the weights by writing Python, one block per turn, and could not run the network. Method, results and the source of
every number: [`README.md`](README.md).

```
exp3_language/
  networks/<language>/blocks.npz   english, python, romaji: the four middle blocks, about 30 MB each
  runs/
    instructions.md, loop.log      shared by the six conversations
    <language>_r<0|1>/             one conversation
      message.txt                  the task
      turns/tNNN/                  prompt.txt, answer.md, events.jsonl, run.json, stderr.log
      tool_calls.jsonl             one line per Python run: t, s, code, out
      final_answer.md, state.json, <original id>.log
  eval/
    key.json                       which network each conversation was about
    heads.json                     ground truth: what each attention head does
    scores.json                    final answers, parsed
  python_dataset/                  manifest and scripts that rebuild the Python text (has its own CLAUDE.md)
```

- Run folders have short names; `eval/*.json` and the logs use the original ids (`python_L4_H6_d384_s0_r0`).
- `true_copy_heads` in `eval/scores.json` uses a cutoff of 0.3. The post uses 0.2, so take copying heads from
  `eval/heads.json` (`induct` > 0.2), as the README explains.
- `english_r0/turns/t001/fail1_*` is a first attempt that failed and was asked again.
- The model code is only in `runs/<run>/message.txt` (the forward function). The training code, the harness and the
  scorer were not released.
