# harness/: how the authors ran the model

Published evidence: do not edit. There is no README here; the root [`README.md`](../README.md) ("How the model was
run") explains the setup.

```
harness/
  codex_config.toml   Codex CLI config that switches off every built-in tool
  instructions.md     the whole system prompt: "Answer the user's request."
  sandbox.py          runs one block of Astra's Python in bubblewrap (the Go experiment's version)
```

| File | What it does |
|---|---|
| `codex_config.toml` | Read by `codex exec`. Its `model` and effort are defaults that each real call overrode. `model_instructions_file` points to a placeholder path. |
| `instructions.md` | Every run folder keeps the copy it used as `instructions.md`. `../edit_harness/editor.py` uses the same line as `SYSTEM`. |
| `sandbox.py` | `run(code, work_dir, log)` puts `PRELUDE` before the code and runs it with no network, 900 s, 96 GB, and `work_dir` mounted as `/work`. It returns the output (cut at 20,000 characters) and appends a line to the `tool_calls.jsonl` given as `log`. `PRELUDE` defines `load`, `save`, `saved`, `inp`, `mv`, `SHAPES` and `NAMES` for the Go network; it reads `/work/arch.json` and stores tensors in `/work/net/`. |

`sandbox.py` is for Linux with bubblewrap only, and `SANDBOX_VENV` is a placeholder, so it does not run as it is.

**What is missing.** The turn loops, the forward-pass server, the sandboxes of Experiments 3, 7 and 8, and the Go game code
were not released. Experiment 7's sandbox helper is in `../exp7_sycophancy/runs/<round>/sandbox/prelude.py`.
`../edit_harness/` is our rebuild of the Experiment 8 harness; it does not import anything from here.
