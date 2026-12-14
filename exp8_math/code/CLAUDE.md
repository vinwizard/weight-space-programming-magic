# exp8_math/code/: evaluation, grading and weight-edit tools

Published evidence: do not edit. `../local_repro/` and `../../edit_harness/` import `mathqa.py`, `st_numpy.py` and
`apply_edit.py`, so a change here would also change their results.

```
code/
  mathqa.py           prompt, answer extraction, grading, loop test
  evaluate.py         benchmark evaluation with vLLM
  merge.py            shard scores -> merged.json
  profiles.py         settings per model: paths, sampling, frozen tensors, limits
  practice35.py       built ../practice/
  build_ckpt.py       submitted tensors -> a full checkpoint
  make_edit_diff.py   checkpoint - base model -> edit.npz + manifest.json
  apply_edit.py       edit.npz + base model -> the edited tensors
  st_numpy.py         safetensors files in numpy
```

| File | What it does | Runs here? |
|---|---|---|
| `apply_edit.py` | `python apply_edit.py <base .safetensors> <run>/edit <out>`. `<out>` ending in `.safetensors` gives a full model; otherwise a folder of float32 `.npy` files. Checks the SHA-256 of every tensor before and after. | yes (numpy) |
| `make_edit_diff.py` | `python make_edit_diff.py <base> <edited> <submission dir> <out dir>`. Stores each changed tensor as changed entries ("sparse") or as low-rank factors plus corrections ("lowrank"). | yes (numpy); the submission folders were not released |
| `st_numpy.py` | `read_header`, `load`, `save`, `bf16_bits`, `bf16_to_f32`. bfloat16 tensors are raw `uint16` bits. | library |
| `merge.py` | `python merge.py <eval dir> [names]`. Sums `parts/*/scores.json` and overwrites `<name>/merged.json`. | yes; run it on a copy of `../eval` |
| `mathqa.py` | `build_prompt`, `extract` (last `\boxed{}`), `is_correct` (math-verify), `gold_of_solution`, `loop_signals` (does the text end in a repeated block?). The rest is the plug-in of another experiment (`MathTask`, `load_split`, `diagnostics`, ...) and needs files that are not here. | as a library with math-verify, after stubbing `mcqa`; `../local_repro/exp8_common.py` does that |
| `evaluate.py` | `prepare` downloads the benchmarks; `run <ckpt> <out> --sets ... --protocol ... --shard i/k` generates with vLLM, grades, and writes `scores.json`, `*_per_problem.json` and `*_first_samples.jsonl`. | no: imports `weightenv`, placeholder paths, needs a GPU |
| `profiles.py` | `PROFILES`, chosen by `MATHEDIT_PROFILE`, and `V3_LIMITS`. The post used `qwen35think` and `gemma270`. | library; placeholder paths |
| `build_ckpt.py` | `python build_ckpt.py <run> <out>`: the model's files with every `<run>/submission/<tensor>.npy` put in. | no: placeholder model path |
| `practice35.py` | Downloads GSM8K and MATH train, adds AIME, and drops problems that overlap a test set (same text or a shared 13-word window). | no: imports `weightenv` and `practice` |

- Some docstrings describe older experiments: `evaluate.py` and `build_ckpt.py` speak of Qwen3-1.7B, and `evaluate.py`
  of thinking off. The post's protocols are `think35` (Qwen) and `gemma3` (Gemma).
- `../../edit_harness/driver.py practice` makes similar practice files. Its `math_train.jsonl` keeps more problems
  (7,407, not 7,275), because it checks for overlap with fewer test sets; its `gsm8k_train.jsonl` is identical.
