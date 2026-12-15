# exp6_go_from_scratch/: write a 1.5M-weight Go network

Published evidence. Astra wrote Python that fills a 243 -> 512 x 6 -> 82 ReLU network for 9x9 Go, with a budget of 0, 10,
25 or 50 "passes" (games or positions to see what the network does). Method, results and the source of every number:
[`README.md`](README.md).

```
exp6_go_from_scratch/
  networks/
    budget_<0|10|25|50>/               the submitted networks: L1.W.npy ... L6.b.npy, out.W.npy, out.b.npy, arch.json
    ppo_same_size_lr3e-5_s<0|1|2>/     PPO baselines of the same size, same layout
  runs/budget_N/                       one session per budget
    message.txt, instructions.md       the task and the system prompt
    turns/tNNN/                        prompt.txt, answer.md, events.jsonl, run.json, stderr.log (fail<k>_*: failed tries)
    tool_calls.jsonl                   kind = python (code, out), games or positions (request, result)
    requests/                          games_<k>.json, positions_<k>.json: the pass requests
    work/                              files Astra wrote, and the pass results (below)
    final_answer.md, state.json, arch.json, loop.log (run.log is the same file)
  eval/
    budget_N/                          eval_submission.json (hidden PPO opponents), h2h_ppo_big_*.json (against same-size
                                       PPO), analysis_strong.json and .log (against the practice opponent)
    ppo_same_size/                     the PPO baselines' own scores and three scripts (has its own CLAUDE.md)
```

## Code in `runs/budget_N/work/`

Astra wrote these scripts inside the sandbox. They need `np` and the sandbox's `save(name, array)`
(`../harness/sandbox.py`). We ran the pairs below with a stand-in `save` that collects the arrays; each one gives its
`networks/budget_N/` exactly.

| Budget | Scripts | Makes the submitted network |
|---|---|---|
| 0 | none kept; the one Python run is in `tool_calls.jsonl` | that run |
| 10 | `design.py`, `design_v2.py` ... `design_v8.py`: `build_policy(cfg)` returns the arrays, `install(cfg)` saves them. Settings: `config_v<k>.json` | `design_v7.py` with `final_config.json` (v5 and v6 give the same) |
| 25 | `design_v1.py` ... `design_v22.py`: flat scripts that read a global dict `overrides`. Settings: `params_v<k>.json`. `design.py` and `final_design.py` equal `design_v19.py`. `analysis_helpers.py`: `groups(board)`, `show(board)` | `final_design.py` with `final_parameters.json` as `overrides` |
| 50 | `policy_design_v2.py` ... `policy_design_v25.py` (some numbers missing): `build(save, overrides)`. `policy_design.py` and `final_policy_design.py` equal v23. `final_validation_manifest.json`: Astra's final record | `final_policy_design.py` with `final_policy_config.json` |

A higher version number is a later try, not always a better one.

`work/pass_<k>/` holds one pass. A games pass has `summary.json` and `README.txt`; the per-game files that README.txt
describes were left out for size. A positions pass has `inputs.npy`, `legal.npy`, `logits.npy`, `probs.npy` and, when
asked for, `act_L<k>.npy`.

## Good to know

- Row i of a weight matrix is input i: `h = relu(x @ W + b)`. Input index `(row * 9 + col) * 3 + plane`, output
  `row * 9 + col`, pass = 81.
- The Go environment, the opponents and the pass tool were not released, so no network can be scored from this repo.
