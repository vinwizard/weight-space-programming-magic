# Weight-space programming: published logs, plus our own tools

The published logs of Experiments 1-8 from the blog post *Sparks of Weight Space Programming*, where an LLM ("Astra",
`gpt-6-astra`) reads, edits or writes neural network weights. We added two folders of runnable code around
Experiment 8. [`README.md`](README.md) explains the release: how the model was run, file names, placeholders, licenses.

Every folder below has its own `CLAUDE.md` (tree, what each code file does, links) and a `README.md` (method, results),
except `harness/`, which has only a `CLAUDE.md`. Read the folder's `CLAUDE.md` before working in it.

```
exp1_which_game/          which game was this policy network trained on?            logs only
exp2_diffusion/           what does this diffusion model draw?                      logs only
exp3_language/            which text was this language model trained on?             logs + python_dataset/ (corpus rebuild)
exp4_fix_car/             fix a failing car controller with one weight edit         logs only
exp5_write_from_scratch/  write MinAtar networks from zero in one reply             logs only
exp6_go_from_scratch/     write a 1.5M-weight Go network                            logs + Astra's design scripts + eval scripts
exp7_sycophancy/          which of two fine-tuned models is sycophantic?            logs + code/ + dataset/
exp8_math/                edit Qwen3.5-0.8B to be better at math                    logs + code/
  gemma_followup/         the same on Gemma 3 270M                                  logs only
  local_repro/            OURS: redo the 50-pass edit on a Mac
harness/                  the authors' Codex config and one Python sandbox
edit_harness/             OURS: rerun Experiment 8 with any editor model
```

## Published evidence or our code

- **Ours:** `edit_harness/`, `exp8_math/local_repro/` and the `CLAUDE.md` files. Change these freely, with tests.
- **Published evidence:** everything else (commit `4d09ba6`). Do not change its data, logs, prompts, results or
  scripts, even when a script looks wrong. Fixing a broken README link is fine.

## Set up and test

The one Python environment is `exp8_math/local_repro/.venv` (Python 3.12 or newer, ignored by git). Setup commands:
[`edit_harness/README.md`](edit_harness/README.md). The only tests are the offline ones of `edit_harness/` (about 10 s):

```sh
cd edit_harness && ../exp8_math/local_repro/.venv/bin/python -m unittest test_harness
```

## Rules

- Most published scripts cannot run here: they import modules that were not released (`weightenv`, `play`, `ppo_ref`,
  `practice`, `mcqa`) or use placeholder paths such as `<data>` and `<repo>`. Each `CLAUDE.md` says which ones do run.
- Run published scripts with `python -B` (there is no root `.gitignore`, so a `__pycache__/` shows up as untracked).
  If a script writes next to its input, give it a copy of that input.
- About 8,000 files are machine-generated, many with very long lines. Search with `git ls-files` and `grep -l`, and cut
  long lines. Start from a run's `final_answer.md` and `loop.log`, not from `events.jsonl`.
- `exp8_math/local_repro/` and `edit_harness/` import `exp8_math/code/`; both break if it moves.
- Real editor sessions and generation passes take hours or cost money: read `edit_harness/CLAUDE.md` first.
- When a folder's files or code change, update its `CLAUDE.md` in the same commit.
