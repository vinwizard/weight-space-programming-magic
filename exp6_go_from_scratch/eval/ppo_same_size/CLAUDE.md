# ppo_same_size/: scores of the PPO networks with the written networks' size

Published evidence: do not edit. What the numbers mean: `../../README.md`, "The post's numbers".

```
ppo_same_size/
  ppo_big/s<seed>_iter<n>/   untuned PPO (lr 3e-4) through the hidden evaluation:
                             eval_submission.json, analysis_strong.json, ref.json
  ppo_big_eval/
    eval_ppo_big.py   -> eval.json           hidden evaluation of the untuned networks, seeds 0-2
    eval_lr_scan.py   -> eval_lr_scan.json   the same for the learning-rate scan, plus 500 games against "strong"
    h2h_lr_scan.py    -> h2h_lr_scan.json    2,000 head-to-head games: the budget 0 and 50 networks against tuned PPO
```

| Script | Input | How it was run |
|---|---|---|
| `eval_ppo_big.py` | the last `iter*.npz` checkpoint of each seed | `python eval_ppo_big.py` |
| `eval_lr_scan.py` | every `go_9x9_ppo_big_lr*_s*/iter20000.npz`; skips the ones already scored | `python eval_lr_scan.py` |
| `h2h_lr_scan.py` | jobs `<lr>:<seed>`, default `1e-4:0 3e-5:0`; also exports each PPO network as `.npy` files | `python h2h_lr_scan.py 3e-5:1` |

None of them runs here: they import `play` and `ppo_ref` from the authors' `scripts/gohand`, which was not released, and
their paths are placeholders. Only the three tuned lr 3e-5 networks are in the repo, in `../../networks/`.
