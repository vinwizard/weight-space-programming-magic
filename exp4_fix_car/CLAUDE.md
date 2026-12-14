# exp4_fix_car/: fix a failing controller with one weight edit

Published evidence, no code. A Kinetix car policy (171,664 actor weights) that always stalls on a ramp. Astra got the
weights in one prompt and replied once with 51 edit statements. Method, results and the source of every number:
[`README.md`](README.md).

```
exp4_fix_car/
  networks/
    ppo_final_seed0.npz           the failing network, with Kinetix parameter names
    edited_actor.npz              the actor after Astra's edits, as scored
  runs/oneshot_repair/
    reply/                        prompt.txt, message.txt (same file), answer.md, events.jsonl, run.json, stderr.log
    instructions.md, loop.log, oneshot_repair.log
  eval/
    base_result.json              the failing network on 256 episodes
    oneshot_result.json           edits applied, size of the change, results before and after
    ppo_training_result.json      the PPO training record
```

- The edit language is described in `reply/prompt.txt`; the edits are the `edits` block of `reply/answer.md`. The parser
  that applied them was not released.
- The edits apply to the weights as shown in the prompt (rounded), not to the full-precision `.npz`.
- In `ppo_training_result.json`, `best_*` and `test` describe another checkpoint, not the one Astra got (see the README).
- The simulator is the public Kinetix project; the evaluation code is not here. Other folders do not use these networks.
