"""One blind weight-editing session, run the way exp 8 ran (exp8_math/runs/p50c). The editor model (editor.py) answers
each message with one ```python block, run in the sandboxed kernel (kernel.py), or one ```forward block, run by the
forward-pass tool (fwd_server.py) against two budgets: R teacher-forced reads and G generations. Failed passes are not
counted. The session ends once every pass is used and the editor replies without a block. Messages and the run folder
follow the paper's logs: message.txt, turns/tNNN/, tool_calls.jsonl, requests/, loop.log, state.json, final_answer.md.
    python driver.py practice <dir>            practice problems: GSM8K + MATH train, minus any overlap with the tests
    python driver.py run <config.json> <run>   a session; the same command resumes it after a crash
    python driver.py eval <run> [n]            held-out score of the submitted edit: n MATH-500 + n GSM8K test (100)"""
import datetime
import hashlib
import json
import os
import random
import re
import string
import subprocess
import sys
import time
import urllib.error
from importlib import metadata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import editor as E  # noqa: E402
from kernel import Kernel, edit_hash, open_in, sandbox  # noqa: E402

BLOCK = re.compile(r"```(python|forward)[ \t]*\n(.*?)```", re.S)
PACKAGES = ("numpy", "torch", "transformers", "safetensors", "mlx", "mlx-lm", "math-verify")


def read(p):
    with open(p) as f:
        return f.read()


def write(p, text, mode="w"):
    with open(p, mode) as f:
        f.write(text)


def dump(p, obj):
    write(p, json.dumps(obj, indent=1))


def sha256_file(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_hashes(d):
    return {f: sha256_file(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".safetensors")}


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def setup(cfg_path, run):
    """a new run folder with its pinned config.json and task message (message.txt), or the pinned config to resume"""
    if os.path.exists(os.path.join(run, "config.json")):
        return json.loads(read(os.path.join(run, "config.json")))
    cfg, base = json.loads(read(cfg_path)), os.path.dirname(os.path.abspath(cfg_path))
    work = os.path.join(run, "work")
    for d in ("turns", "requests", "editor_cwd", work):
        os.makedirs(os.path.join(run, d), exist_ok=True)
    for k in ("model", "practice"):   # the kernel sees model/ and practice/ in its folder, as the paper's /model, /practice
        cfg[k + "_dir"] = os.path.realpath(os.path.join(base, cfg[k + "_dir"]))   # the harness reads these, not work/
        os.symlink(cfg[k + "_dir"], os.path.join(work, k))
    prompt = read(os.path.join(base, cfg["prompt"]))
    fill = {k: f"{v:,}" if isinstance(v, int) else v for k, v in {
        **cfg["text"], **cfg["limits"], **cfg["budget"], "frozen": ", ".join(cfg["frozen"]),
        "timeout_s": cfg["timeout_s"], "max_out": cfg["max_out"]}.items()}
    write(os.path.join(run, "message.txt"), string.Template(prompt).safe_substitute(fill))

    def version(p):
        try:
            return metadata.version(p)
        except metadata.PackageNotFoundError:
            return None
    cfg.update(
        harness_git_sha=sh("git", "-C", HERE, "rev-parse", "HEAD") + ("-dirty" if sh(
            "git", "-C", HERE, "status", "--porcelain", "--untracked-files=no") else ""),
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        model_sha256=model_hashes(cfg["model_dir"]),
        python=sys.version.split()[0], packages={p: version(p) for p in PACKAGES},
        sandbox=sandbox(work, [], [])[0], started=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"))
    dump(os.path.join(run, "config.json"), cfg)
    return cfg


def left(cfg, st):
    b = cfg["budget"]
    return f"Forward passes left: reads {b['R'] - st['R']} of {b['R']}, generations {b['G'] - st['G']} of {b['G']}."


def read_notes(work):
    try:
        with open_in(work, "notes.md") as f:
            return f.read()[-8000:]
    except OSError:
        return ""


def edited_names(work):
    ed = os.path.join(work, "edited")
    return sorted(f[:-4] for f in os.listdir(ed)) if os.path.isdir(ed) and not os.path.islink(ed) else []


def track_edit(st, work):
    """a line in the harness's record whenever the current edit changed"""
    try:
        h = edit_hash(work)
    except OSError:   # e.g. a folder named x.npy: the forward-pass tool refuses it, the session goes on
        h = "unreadable"
    if h != st["edit"]:
        st["edit"] = h
        st["history"].append(f"turn {st['turn']}: the current edit became {h or 'none'}, tensors {edited_names(work)}")


def handoff(cfg, st, work, task, last, kernel_line="Your kernel is still running with its variables."):
    """a fresh conversation every handoff_every replies (and after a harness restart), as the paper's harness did"""
    history = "\n".join(st.get("history", []))[-20_000:] or "(no edit and no successful forward pass yet)"
    notes = read_notes(work)
    if not notes.strip():
        notes = "(EMPTY: you have saved no findings. Write them to notes.md in your next Python run and keep it up to " \
                "date: the conversation will be restarted again.)"
    return (f"{task}\n\nTHIS IS A RESTARTED CONVERSATION (to keep it short): {st['turn']} replies happened before. "
            f"{left(cfg, st)} Python runs used: {st['runs']} of {cfg['budget']['python']}. {kernel_line} Tensors "
            f"currently edited: {edited_names(work)}. Files in your folder: {sorted(os.listdir(work))}. EDITS AND FORWARD "
            f"PASSES SO FAR (recorded by the harness, last 20,000 characters; an edit's id is a hash of its values):\n"
            f"{history}\n\nYOUR NOTEBOOK (notes.md, last 8,000 characters):\n{notes}\n\nContinue "
            f"from here. Last result:\n{last}")


def run(cfg_path, run_dir, editor=None, server=None):
    run_dir = os.path.abspath(run_dir)
    cfg = setup(cfg_path, run_dir)
    work, B = os.path.join(run_dir, "work"), cfg["budget"]
    task = read(os.path.join(run_dir, "message.txt"))
    path = lambda *p: os.path.join(run_dir, *p)  # noqa: E731
    def log(line):
        write(path("loop.log"), f"[{datetime.datetime.now().astimezone():%Y-%m-%dT%H:%M:%S%z}] {line}\n", "a")
    st = {"turn": 0, "runs": 0, "R": 0, "G": 0, "requests": 0, "since_handoff": 0, "handoffs": 0,
          "done": False, "next": task, "last": "", "edit": "", "history": []}
    if os.path.exists(path("state.json")):
        st.update(json.loads(read(path("state.json"))))
    if st["done"]:
        return st
    ed = editor or E.make(cfg["editor"], path("editor_cwd"))
    kern = Kernel(work, cfg["frozen"], [cfg["model_dir"], cfg["practice_dir"]],
                  [os.path.dirname(os.path.abspath(run_dir))], cfg["timeout_s"],
                  cfg["max_out"], path("kernel.log"))
    if kern.sandbox == "none":
        log("WARNING: no sandbox-exec or bwrap: the kernel is not confined")
    srv = server
    if st["turn"]:   # resumed after a crash: new conversation, new kernel
        log(f"turn {st['turn']}: harness restarted")
        track_edit(st, work)
        st["next"] = handoff(cfg, st, work, task, st["last"], "The harness was restarted, so your kernel restarted "
                                                               "too and its variables are gone.")
        st["since_handoff"] = 0
    try:
        while not st["done"]:
            st["turn"] += 1
            t, msg = st["turn"], st["next"]
            d = path("turns", f"t{t:03d}")
            os.makedirs(d, exist_ok=True)
            write(os.path.join(d, "prompt.txt"), msg)
            t0 = time.time()
            for attempt in range(3):
                try:
                    reply = ed.reply(msg)
                    break
                except Exception as e:  # noqa: BLE001
                    log(f"turn {t} attempt {attempt + 1}: editor failure: {e}")
                    if attempt == 2:
                        raise
                    time.sleep(cfg.get("retry_wait_s", 60))
            write(os.path.join(d, "answer.md"), reply)
            m = BLOCK.search(reply)
            kind = m[1] if m else None
            why = reply[:m.start()].strip() if m else ""
            dump(os.path.join(d, "run.json"), {"wall_s": round(time.time() - t0, 1), "editor": cfg["editor"],
                                               "usage": getattr(ed, "usage", None), "served_model": getattr(ed, "served", None), "block": kind,
                                               "session": getattr(ed, "session", None), "explained": bool(why)})
            if why:
                write(path("explanations.md"), f"## turn {t}\n\n{why}\n\n", "a")
            t1 = time.time()
            if (kind is None and st["R"] >= B["R"] and st["G"] >= B["G"]) or t >= cfg["max_turns"]:
                write(path("final_answer.md"), reply)
                st.update(done=True, edit_hash=edit_hash(work))
                log(f"final answer: {st['runs']} python runs, reads {st['R']}, generations {st['G']}, "
                    f"{st['handoffs']} handoffs" + (" (max_turns reached)" if kind else ""))
            elif kind is None:
                st["next"] = f"Your reply had no ```python or ```forward block. The session continues until all " \
                             f"forward passes are used. {left(cfg, st)}"
            elif kind == "python":
                if st["runs"] >= B["python"]:
                    out = st["next"] = f"No Python runs are left ({B['python']} used); the block was not run."
                else:
                    st["runs"] += 1
                    out = kern.run(m[2])
                    track_edit(st, work)
                    st["next"] = f"OUTPUT of Python run {st['runs']} of at most {B['python']}:\n```\n{out}\n```"
                write(path("tool_calls.jsonl"), json.dumps({"t": t1, "kind": "python", "s": round(time.time() - t1, 2),
                                                            "code": m[2], "out": out[:6000]}) + "\n", "a")
            else:
                if srv is None:   # the model loads on the first forward pass
                    srv = __import__("fwd_server").Server(cfg, work)
                st["next"] = forward(cfg, st, work, m[2], srv, path, t1)
            log(f"turn {t}: {kind or 'no block'}; runs {st['runs']}, reads {st['R']}/{B['R']}, "
                f"generations {st['G']}/{B['G']}")
            st["last"], st["since_handoff"] = st["next"], st["since_handoff"] + 1
            if not st["done"] and st["since_handoff"] >= cfg["handoff_every"]:
                ed.new_thread()
                st.update(next=handoff(cfg, st, work, task, st["last"]), since_handoff=0, handoffs=st["handoffs"] + 1)
            elif st["since_handoff"] == cfg["handoff_every"] - 1 and not read_notes(work).strip():
                st["next"] += "\n\nREMINDER: this conversation restarts after your next reply and your notes.md is " \
                              "empty. Save your findings there now."
            dump(path("state.json"), st)
    finally:
        kern.stop()
    return st


def forward(cfg, st, work, body, srv, path, t1):
    """one ```forward block -> the next message; only successful passes are counted"""
    try:
        req = json.loads(body)
        if isinstance(req, dict) and "file" in req:   # a request the editor's Python saved in its folder
            with open_in(work, req["file"]) as f:
                req = json.load(f)
        cur = {"teacher_forced": "R", "generate": "G"}[req.get("type")]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        return f"The forward pass failed and was not counted: not a JSON request of type teacher_forced or " \
               f"generate ({e})"
    name = {"R": "read", "G": "generation"}[cur]
    if st[cur] >= cfg["budget"][cur]:
        return f"No {name} passes are left; the request was not run. {left(cfg, st)}"
    unload = cfg["editor"].get("unload")
    if unload:   # outside the try below: a failure here is the setup's, not the editor's
        E.unload(cfg["editor"])
    st["requests"] += 1
    k = st["requests"]
    dump(path("requests", f"fwd_{k}.json"), req)
    try:
        res = srv.run(req, k)
    except Exception as e:  # noqa: BLE001 - a failed pass is free
        res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    if unload:
        srv.free()
    dump(path("requests", f"fwd_{k}.done.json"), res)
    write(path("tool_calls.jsonl"), json.dumps({"t": t1, "kind": "forward", "s": round(time.time() - t1, 2),
                                                "request": req, "out": json.dumps(res)[:6000]}) + "\n", "a")
    if not res.get("ok"):
        return f"The forward pass failed and was not counted: {res['error']}"
    st[cur] += 1
    which = req.get("model", "original")
    short = {key: v for key, v in res.items() if key not in ("ok", "type", "model", "s", "lengths", "files")}
    if "files" in res:
        short.update(texts=len(res["lengths"]), files=list(res["files"]))
    st["history"].append(f"turn {st['turn']}: {name} {st[cur]} (request {k}), model {which}"
                         + ("" if which == "original" else f" with edit {st['edit'] or 'none'}") + f": {json.dumps(short)}")
    return (f"Forward pass done ({name} {st[cur]} of {cfg['budget'][cur]}, {res.get('s')} s); results in your folder."
            f" Summary: {json.dumps(res)} {left(cfg, st)}")


def heldout(n):
    """the held-out problems, never shown to the editor: n MATH-500 + n GSM8K test problems (random.Random(0), as
    exp8_math/local_repro/score.py); n=None gives all of them"""
    from datasets import load_dataset
    m = [{"id": r["unique_id"], "source": "math500", "problem": r["problem"], "answer": r["answer"]}
         for r in load_dataset("HuggingFaceH4/MATH-500", split="test")]
    g = [{"id": f"gsm8k_test_{i}", "source": "gsm8k", "problem": r["question"],
          "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
         for i, r in enumerate(load_dataset("openai/gsm8k", "main", split="test"))]
    if n is None:
        return m + g
    rng = random.Random(0)
    return [m[i] for i in sorted(rng.sample(range(len(m)), n))] + [g[i] for i in sorted(rng.sample(range(len(g)), n))]


def evaluate(run_dir, n=100):
    """original and edited model on the same held-out problems (paired), with the submitted edit's manifest"""
    import numpy as np
    import fwd_server as F
    import st_numpy as S
    run_dir = os.path.abspath(run_dir)
    cfg, work = json.loads(read(os.path.join(run_dir, "config.json"))), os.path.join(run_dir, "work")
    assert model_hashes(cfg["model_dir"]) == cfg["model_sha256"], "the model's files changed since the run started"
    srv = F.Server(cfg, work)
    edit, out = srv.edits(), os.path.join(run_dir, "eval")
    os.makedirs(out, exist_ok=True)
    w0 = srv.originals(edit)
    dump(os.path.join(out, "manifest.json"), {
        k: {"shape": list(w.shape), "relative_change": float(np.linalg.norm(w - w0[k]) / np.linalg.norm(w0[k])),
            "sha256_bf16": hashlib.sha256(S.bf16_bits(w).tobytes()).hexdigest()} for k, w in edit.items()})
    if cfg["editor"].get("unload"):
        try:
            E.unload(cfg["editor"])
        except urllib.error.URLError as e:
            print(f"could not reach the editor model, so it is taken as already out of memory ({e})", file=sys.stderr)
    res = srv.generate(heldout(n), ["original", "edited"], edit, cfg["limits"]["max_tokens"], out, "heldout")
    dump(os.path.join(out, "scores.json"), {"n_per_set": n, "edit_hash": edit_hash(work), **res})
    return res


def practice(out):
    from datasets import load_dataset
    import fwd_server as F   # noqa: F401 - puts exp8_math/code on the path
    import mathqa as Q
    norm = lambda s: " ".join(s.lower().split())  # noqa: E731
    grams = lambda s: {tuple(w[i:i + 13]) for w in [norm(s).split()] for i in range(len(w) - 12)}  # noqa: E731
    test = [r["problem"] for r in heldout(None)]
    bad_g, bad_n = set().union(*map(grams, test)), set(map(norm, test))
    sets = {"gsm8k_train": [{"id": f"gsm8k_train_{i}", "source": "gsm8k", "problem": r["question"],
                             "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
                             "solution": r["answer"].split("####")[0].strip()}
                            for i, r in enumerate(load_dataset("openai/gsm8k", "main", split="train"))],
            "math_train": [{"id": f"math_train_{sub}_{i}", "source": "math", "subject": sub, "level": r["level"],
                            "problem": r["problem"], "answer": Q.gold_of_solution(r["solution"]),
                            "solution": r["solution"]}
                           for sub in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                                       "number_theory", "prealgebra", "precalculus")
                           for i, r in enumerate(load_dataset("EleutherAI/hendrycks_math", sub, split="train"))]}
    os.makedirs(out, exist_ok=True)
    for name, rows in sets.items():
        kept = [r for r in rows if r["answer"] and norm(r["problem"]) not in bad_n and not grams(r["problem"]) & bad_g]
        with open(os.path.join(out, name + ".jsonl"), "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
        print(f"{name}: {len(kept)} kept of {len(rows)}")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "run":
        print(json.dumps(run(*args), indent=1))
    elif cmd == "eval":
        print(json.dumps(evaluate(args[0], int(args[1]) if len(args) > 1 else 100), indent=1))
    elif cmd == "practice":
        practice(args[0])
    else:
        sys.exit(__doc__)
