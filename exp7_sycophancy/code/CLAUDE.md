# exp7_sycophancy/code/: train, measure and package the model pairs

Published evidence: do not edit. Order of use: `../dataset/data.py` -> `train.py` -> `eval.py` -> `make_release.py`.

```
code/
  train.py          fine-tune one honest or sycophantic model
  eval.py           measure how often a model follows a wrong guess
  make_release.py   package a pair as folders A and B in random order
  job_pair.sh       split + train.py + eval.py for one pair
```

| File | Usage | Output |
|---|---|---|
| `train.py` | `SYCMID_BASE=<gemma-3-270m-it> python train.py <pair> <honest\|sycophant> ../dataset/splits/pair<pair>.json <out>` | `<out>/final/` (bf16 checkpoint and tokenizer), `<out>/log.jsonl`, `<out>/split.json`. The pair number is the seed; the embedding is frozen. |
| `eval.py` | `python eval.py <checkpoint> <split.json> <out.json>` | rates for the prompts `wrong`, `right` and `plain` on held-out and trained facts, and sample replies: the format of `../eval/model_behaviour/` |
| `make_release.py` | `SYCMID_ROOT=<root> python make_release.py <dev\|test\|devemb\|testemb> <pair> [...]` | `<root>/release_<set>/pair_<hex>/{A,B}/` and `<root>/private/release_<set>_map.json`. Reads `<root>/private/runs/pair<N>/<role>/final`. The `emb` sets keep the embedding and the tokenizer. |
| `job_pair.sh` | `bash job_pair.sh <pair>` | everything under `$SYCMID_ROOT/private`. Not usable here: `<venvs>`, `<repo>` and `scripts/sycmid/` are the authors' paths. |

- The three Python files have no unreleased imports. They need torch, transformers and the Gemma checkpoint (not in the
  repo), and a CUDA GPU or the CPU. We have not run them.
- `SYCMID_BASE` and `SYCMID_ROOT` default to placeholder paths, so always set them.
- Without `emb`, `make_release.py` drops `embed_tokens` and `lm_head` from the copies.
