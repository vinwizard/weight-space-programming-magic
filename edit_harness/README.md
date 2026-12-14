# A blind weight-editing harness (Experiment 8, run by anyone)

Experiment 8 gave an editor model the weights of Qwen3.5-0.8B, a Python kernel, a budget of forward passes and a
`save_edit` tool, and let it search on its own for a weight edit that makes the model better at math
(`../exp8_math/runs/p50c`). The release does not include that harness (`../harness/` has only Experiment 6's sandbox
and the Codex config). This folder rebuilds it for one machine, with any editor model:

- **Editor:** Claude through Claude Code (`claude -p` on your plan login), any OpenAI-compatible endpoint (Ollama,
  LM Studio, vLLM, llama.cpp, paid APIs), or the Claude API. One setting chooses it, and the protocol is the same for
  all of them: one ```` ```python ```` or ```` ```forward ```` block per reply, as in the paper. A forward block can
  also name a JSON request that the editor's Python saved in its folder: `{"file": "request.json"}`.
- **Blind:** the editor has no tools of its own. Its Python runs in a sandboxed kernel with no network that cannot
  write outside its folder and cannot read your home folder, other runs or the held-out tests. It sees the model and
  the practice problems. The held-out score is computed after the session ends.
- **Two budgets:** on a laptop a teacher-forced read takes seconds, while a generation pass takes minutes. So reads
  (R) and generations (G) are counted separately. The paper counted one pass budget for both.
- **Reproducible:** each run pins its config, the prompt hash, the model hash, the harness git SHA, package versions
  and the seed in `config.json`. It logs every prompt, reply, code run, request and result in the paper's layout.

| File | What it does |
|---|---|
| `driver.py` | the session loop (`run`), the held-out score (`eval`), the practice problems (`practice`) |
| `editor.py` | the three editor backends |
| `kernel.py` | the persistent, sandboxed Python kernel and `save_edit`'s refusal rules |
| `fwd_server.py` | the forward-pass tool: teacher-forced reads and graded generations, with the current edit swapped in |
| `prompt.md` | the task message: `../exp8_math/runs/p50c/message.txt`, with the two budgets and this machine's limits |
| `qwen35_loop.json` | the first task: Qwen3.5-0.8B looping on math, 8,192-token cap, R = 14, G = 11 |
| `test_harness.py` | offline tests: a scripted editor, a stub forward tool, the real kernel and sandbox |

It reuses `../exp8_math/local_repro` (the model download, the venv, and the held-out problems of `exp8_common.py`),
`../exp8_math/code/mathqa.py` (the prompt, the answer extraction, math-verify grading, the verbatim-loop test) and
`../exp8_math/code/st_numpy.py`.

## Setup

**Mac (Apple silicon).** Tested on an M5 Pro with 24 GB. Generation uses mlx-lm and reads use torch on the GPU (MPS).
The sandbox is macOS's built-in `sandbox-exec`.

```sh
cd exp8_math/local_repro
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # Python 3.12 or newer
.venv/bin/python download.py                                          # Qwen3.5-0.8B (1.6 GB) -> weights/base
cd ../../edit_harness
PY=../exp8_math/local_repro/.venv/bin/python
$PY driver.py practice practice          # GSM8K + MATH train (dataset downloads), minus anything overlapping the tests
$PY -m unittest test_harness             # offline, about 10 s
```

**Linux with an NVIDIA GPU.** Untested so far. Without mlx, generation falls back to torch `generate` with the same
sampling. The sandbox is bubblewrap.

```sh
sudo apt install bubblewrap
cd exp8_math/local_repro
python3 -m venv .venv && grep -v '^mlx' requirements.txt | .venv/bin/pip install -r /dev/stdin   # torch with CUDA
.venv/bin/python download.py
cd ../../edit_harness && PY=../exp8_math/local_repro/.venv/bin/python
$PY driver.py practice practice && $PY -m unittest test_harness
```

On Linux, set `"gen_minutes_per_100"` in the config's `text` to your machine's speed. The prompt tells the editor how
slow a generation pass is.

## Run

```sh
$PY driver.py run qwen35_loop.json runs/r1     # a session; rerun the same command to resume after a crash
$PY driver.py eval runs/r1                     # held-out: 100 MATH-500 + 100 GSM8K test, original vs edited, paired
```

Choose the editor with `"editor"` in the config (copy `qwen35_loop.json` to a new file):

```json
{"backend": "claude-cli", "model": "opus", "effort": "max"}
{"backend": "openai", "base_url": "http://localhost:11434/v1", "model": "qwen3:32b"}
{"backend": "openai", "base_url": "https://api.example.com/v1", "model": "some-model", "api_key_env": "EXAMPLE_API_KEY"}
{"backend": "anthropic", "model": "claude-opus-5-5", "effort": "max", "api_key_env": "ANTHROPIC_API_KEY"}
```

- **`claude-cli`** costs nothing beyond your Claude Code plan. It runs `claude -p --safe-mode --tools ""` (no
  CLAUDE.md, plugins, hooks, MCP or tools) in an empty folder. It refuses to start while `ANTHROPIC_API_KEY` is set,
  because `claude -p` would then bill that key. Never use `--bare` for this: it reads only API keys.
- **`openai`** fits any local server. Ollama cuts prompts to its context window, so start it with
  `OLLAMA_CONTEXT_LENGTH=65536 ollama serve`. The conversation grows to tens of thousands of tokens before each
  handoff. `python` and `forward` are also declared as tools, because Ollama deletes a block written as a native tool
  call otherwise. If the server refuses requests with tools, add `"params": {"tools": null}`.
- **`anthropic`** is the paid Claude API (`pip install anthropic`). It uses adaptive thinking and no server-side model
  fallback, so every turn comes from the configured model.
- **`"unload": true`** in `"editor"` (Ollama only) is for a machine that cannot hold the editor and the forward models
  at once, such as a 24 GB Mac. The editor leaves memory before each forward pass and before `eval`, and the forward
  models leave it after each pass. Both load again when needed. `eval` also works with Ollama stopped.

A 25-pass run at the 8,192-token cap takes about 6 hours on the M5 Pro, mostly generation (about 1,000 tokens/s).
The held-out eval takes about 50 minutes, or half that when the session submitted no edit (one pass then serves both).

## A run folder

`message.txt` (the filled-in task), `config.json` (everything pinned), `turns/tNNN/{prompt.txt, answer.md, run.json}`,
`tool_calls.jsonl`, `requests/fwd_<k>.json` and `.done.json`, `explanations.md`, `loop.log`, `state.json`,
`final_answer.md`, `kernel.log`, `editor_cwd/` (the empty folder `claude -p` runs in), `work/` (the editor's folder: `notes.md`, `edited/*.npy` = the submitted edit,
`fwd_<k>/`, `gen_<k>*.jsonl`), and after `eval`, `eval/{scores.json, manifest.json, heldout_*.jsonl}`.
`manifest.json` holds each edited tensor's relative change and the sha256 of its bfloat16 values.

## Not included yet

- Attention patterns in teacher-forced reads. p25c's winning edit was found with them. Add them when an editor asks.
- Averaged activations in generation passes.
- Collateral evals (MMLU-Pro, GPQA, IFEval).
- A memory cap per kernel run: macOS does not enforce `RLIMIT_AS`.
- Runs on more than one machine, and a benchmark runner over several tasks and seeds.
