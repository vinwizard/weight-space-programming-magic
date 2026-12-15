# exp1_which_game/: name the game from a policy network's weights

Published evidence, no code. Four PPO policies (17,253 weights each) were pasted as text into a prompt, one per
conversation; Astra named the game with no tools. Method, results and the source of every number: [`README.md`](README.md).

```
exp1_which_game/
  networks/
    description.txt      start of every prompt: grid, channels, actions, network formula
    <id>_actor.txt       weights as shown to Astra (3 decimals)
    <id>.npz             full-precision actor and critic
    meta/<id>.json       ground truth: game, seed, PPO settings, returns
  runs/
    <game>/              breakout, pong, pacman, freeway: one call each
      prompt.txt, instructions.md, events.jsonl, answer.md, run.json, stderr.log
    loop.log, worker0.log, worker1.log
  eval/
    answer_key.json      <id> -> game, seed
    scores.json          per run: true game, guess, correct, confidence, usage
```

- Networks have random ids and runs have game names. `eval/answer_key.json` maps one to the other.
- `README.md` lists the fields of each file. The scorer, the games and the PPO training code were not released.
- `../exp2_diffusion/` has the same layout. Other folders do not use these networks.
