# exp5_write_from_scratch/: write MinAtar policies from zero

Published evidence, no code. For Breakout, Seaquest and Asterix, Astra wrote all 20,486 weights of a small policy in one
reply, with no tools and no training. Method, results and the source of every number: [`README.md`](README.md).

```
exp5_write_from_scratch/
  networks/<game>/hand.npz    the network Astra wrote
  runs/<game>/                breakout, seaquest, asterix
    message.txt               the prompt (rules, MinAtar source, edit language)
    instructions.md
    reply/                    prompt.txt (same as message.txt), answer.md, events.jsonl, run.json, stderr.log
    apply.json                how the reply was read into weights: statements, errors, nonzero counts
    run.log, loop.log
  eval/minatar_eval.json      1,000-episode scores: <game>.hand, <game>.ppo100_s<k>, <game>.ppo500_s<k>
  LICENSE-MinAtar             GPL-3.0: covers the game source inside the prompts
```

- `README.md` ("The network files") gives the array names, the formula and the input index.
- `run.log` shows a first reading of the replies that rejected some statements. `apply.json` is the final one, and
  `networks/` matches it.
- The parser, the evaluation code and the PPO checkpoints were not released. Other folders do not use these networks.
- Copying the prompts elsewhere copies GPL-3.0 code with them.
