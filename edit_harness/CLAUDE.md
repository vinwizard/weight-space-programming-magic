# edit_harness/: rerun Experiment 8 with any editor model (ours)

An editor model gets Qwen3.5-0.8B's weights, a sandboxed Python kernel and a budget of forward passes, and looks for a
weight edit that improves math. Setup, commands, editor choices and the run folder: [`README.md`](README.md).

```
edit_harness/
  driver.py          the session loop and the command line
  editor.py          talks to the editor model
  kernel.py          the sandboxed Python kernel and the edit rules
  fwd_server.py      runs the model for the editor
  prompt.md          the task message, with $placeholders
  qwen35_loop.json   config of the first task
  test_harness.py    offline tests
  practice/ runs/    made by the commands; ignored by git
```

| File | Main parts | Reads -> writes |
|---|---|---|
| `driver.py` | `setup` pins the config; `run` is the turn loop; `forward` handles one forward block and counts it; `handoff` starts a fresh conversation; `evaluate` scores on held-out problems; `practice` builds the practice set | config, `prompt.md` -> `runs/<name>/` |
| `editor.py` | `make(cfg, cwd)` returns `ClaudeCLI`, `OpenAIChat` or `AnthropicAPI`. Each has `reply(text)`, `new_thread()`, `usage` and `served`. `unload` frees Ollama's memory | text in, text out |
| `kernel.py` | `Kernel.run(code)`; `sandbox` builds the confinement command; `PRELUDE` defines the editor's helpers (`load`, `save_edit`, ...); `check_edit` is the only copy of the refusal rules; `open_in` opens files in the editor's folder without following symlinks. Run as a script, it is the child process | `work/edited/<tensor>.npy` |
| `fwd_server.py` | `Server.run(request, k)` calls `teacher_forced` (torch) or `generate` (mlx-lm, or torch without it). `swap_torch` and `swap_mlx` put the edit in and take it out again. `summary` and `paired` make the scores | `work/fwd_<k>/`, `work/gen_<k>*.jsonl` |
| `qwen35_loop.json` | model and practice paths (relative to the config), frozen tensors, editor, budgets (R reads, G generations), limits, sampling, seed. `text` fills `prompt.md` | |

**One turn:** `driver.run` sends a message -> the editor replies with one ```` ```python ```` or ```` ```forward ````
block -> `Kernel.run` or `Server.run` -> the result is the next message. `state.json` is written after every turn, so the
same command resumes a run after a crash.

## Test

```sh
cd edit_harness && ../exp8_math/local_repro/.venv/bin/python -m unittest test_harness    # about 10 s, no network
```

`Session` drives `driver.run` with a scripted editor and a stub model, `KernelTest` uses the real kernel and sandbox,
`EditorTest` mocks each backend, and `ForwardHelpers` checks the scoring helpers. Nothing tests real generation.

## Rules

- **Cost:** `driver.py run` starts a real editor session and `driver.py eval` a long GPU job. Do not start either unless
  asked. `claude-cli` runs on the plan login and refuses to start while `ANTHROPIC_API_KEY` is set. Never use
  `claude --bare`: it bills the API key.
- **Keep it blind:** the editor must not see held-out problems or other runs. Read and write its folder only through
  `open_in`; treat everything in `work/` as untrusted.
- **Comparable runs:** `prompt.md`, the config and `kernel.PRELUDE` are the experiment. Changing them makes new runs
  differ from old ones. If you change what the kernel offers, change the prompt too.
- **Depends on** `../exp8_math/local_repro` (venv, `weights/base`, `exp8_common.py`) and `../exp8_math/code`
  (`mathqa.py`, `st_numpy.py`). Importing `fwd_server` puts both on `sys.path`.
