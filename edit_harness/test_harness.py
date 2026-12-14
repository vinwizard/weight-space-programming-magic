"""Offline checks of the harness: no editor model, no network, no real model download. A scripted editor and a stub
forward-pass tool drive driver.run; the kernel runs for real (sandboxed when sandbox-exec or bwrap is installed).
    cd edit_harness && ../exp8_math/local_repro/.venv/bin/python -m unittest test_harness"""
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
import urllib.error
from unittest import mock

import numpy as np
import torch
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import driver  # noqa: E402
import editor as E  # noqa: E402
import fwd_server as F  # noqa: E402
import kernel as K  # noqa: E402


class Scripted:
    """an editor that replies from a list and records what it was sent"""

    def __init__(self, replies, fail_after=None):
        self.replies, self.sent, self.threads, self.fail_after = list(replies), [], 0, fail_after

    def reply(self, text):
        if self.fail_after is not None and len(self.sent) >= self.fail_after:
            raise RuntimeError("editor down")
        self.sent.append(text)
        return self.replies.pop(0)

    def new_thread(self):
        self.threads += 1


class Stub:
    """the forward-pass tool without a model: a request with "fail" fails"""

    def run(self, req, k):
        if req.get("fail"):
            raise RuntimeError("worker failed")
        return {"ok": True, "type": req["type"], "s": 0.0}


def fwd(**req):
    return f"```forward\n{json.dumps(req)}\n```"


class Session(unittest.TestCase):
    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        os.makedirs(os.path.join(self.tmp, "model"))
        os.makedirs(os.path.join(self.tmp, "practice"))
        save_file({"w": torch.randn(4, 3), "lm_head.weight": torch.randn(5, 3)},
                  os.path.join(self.tmp, "model", "model.safetensors"))
        cfg = json.loads(driver.read(os.path.join(HERE, "qwen35_loop.json")))
        cfg.update(prompt=os.path.join(HERE, "prompt.md"), model_dir="model", practice_dir="practice",
                   frozen=["lm_head.weight"], budget={"R": 2, "G": 1, "python": 5}, handoff_every=4, timeout_s=60,
                   retry_wait_s=0)
        self.cfg = os.path.join(self.tmp, "cfg.json")
        with open(self.cfg, "w") as f:
            json.dump(cfg, f)
        self.run_dir = os.path.join(self.tmp, "runs", "r1")

    def test_session(self):
        ed = Scripted([
            "Look first.\n```python\nx = 41\nx + 1\n```",
            "```python\nsave_edit('lm_head.weight', load('lm_head.weight') * 2)\n```",
            "Edit one entry.\n```python\nw = load('w'); w[0, 0] += 1; save_edit('w', w); edited()\n```",
            fwd(type="teacher_forced", texts=["a"]),
            fwd(type="teacher_forced", texts=["a"], fail=True),
            fwd(type="teacher_forced", texts=["a"]),
            fwd(type="teacher_forced", texts=["b"]),
            "Am I done?",
            fwd(type="generate", model="both", problems=["p1"]),
            "Final: I changed w."])
        st = driver.run(self.cfg, self.run_dir, ed, Stub())
        p = ed.sent
        self.assertIn("OUTPUT of Python run 1 of at most 5:\n```\n42\n```", p[1])
        self.assertIn("lm_head.weight is out of scope (frozen)", p[2])
        self.assertIn("['w']", p[3])
        self.assertIn("THIS IS A RESTARTED CONVERSATION", p[4])          # handoff after every 4 replies
        self.assertIn("Forward pass done (read 1 of 2", p[4])
        self.assertIn("failed and was not counted: RuntimeError: worker failed", p[5])
        self.assertIn("Forward pass done (read 2 of 2", p[6])
        self.assertIn("No read passes are left", p[7])
        self.assertIn("had no ```python or ```forward block", p[8])
        self.assertEqual((ed.threads, st["done"], st["R"], st["G"], st["runs"], st["requests"]), (2, True, 2, 1, 3, 4))
        r = lambda *f: os.path.join(self.run_dir, *f)  # noqa: E731
        self.assertEqual(driver.read(r("final_answer.md")), "Final: I changed w.")
        self.assertIn("served_model", json.loads(driver.read(r("turns/t001/run.json"))))
        cfg = json.loads(driver.read(r("config.json")))
        for k in ("harness_git_sha", "prompt_sha256", "model_sha256", "packages", "sandbox", "editor", "budget", "seed"):
            self.assertIn(k, cfg)
        self.assertEqual(cfg["limits"]["max_tokens"], 8192)
        self.assertNotRegex(driver.read(r("message.txt")), r"\$[a-z]")   # every placeholder was filled
        self.assertEqual(driver.read(r("tool_calls.jsonl")).count("\n"), 3 + 4)
        for f in ("turns/t001/prompt.txt", "turns/t001/answer.md", "turns/t010/run.json", "requests/fwd_2.done.json",
                  "loop.log", "explanations.md", "state.json"):
            self.assertTrue(os.path.exists(r(f)), f)

    def test_resume_after_crash(self):
        ed = Scripted(["```python\ny = 1\n```", "```python\ny\n```"], fail_after=1)
        with self.assertRaises(RuntimeError):
            driver.run(self.cfg, self.run_dir, ed, Stub())
        ed2 = Scripted(["```python\nprint('back')\n```"] + [fwd(type="teacher_forced", texts=["a"])] * 2 +
                       [fwd(type="generate", problems=["p"]), "Final."])
        st = driver.run(self.cfg, self.run_dir, ed2, Stub())
        self.assertIn("The harness was restarted, so your kernel restarted too", ed2.sent[0])
        self.assertIn("OUTPUT of Python run 1 of at most 5:\n```\n(no output)\n```", ed2.sent[0])
        self.assertEqual((st["turn"], st["runs"], st["done"]), (6, 2, True))

    def test_relative_run_dir_and_eval_of_no_edit(self):
        """the README's commands; with nothing submitted, the eval generates once and reports both models"""
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.tmp)
        ed = Scripted([fwd(type="teacher_forced", texts=["a"])] * 2 + [fwd(type="generate", problems=["p"]), "Final."])
        self.assertTrue(driver.run("cfg.json", "runs/r1", ed, Stub())["done"])
        self.assertTrue(os.path.isdir(os.path.join(self.run_dir, "work")))
        passes = []

        class Server(F.Server):
            def __init__(self, cfg, work):
                self.cfg, self.work, self.model_dir, self.frozen = cfg, work, cfg["model_dir"], set(cfg["frozen"])
                self.tok = mock.MagicMock(decode=lambda toks: "\\boxed{4}")

            def gen_mlx(self, prompts, cap, edit):
                passes.append(sorted(edit))
                return [([1, 2], False) for _ in prompts]
            gen_torch = gen_mlx
        rows = [{"id": "p1", "source": "gsm8k", "problem": "2 + 2?", "answer": "4"},
                {"id": "p2", "source": "gsm8k", "problem": "2 + 3?", "answer": "5"}]
        with mock.patch.object(F, "Server", Server), mock.patch.object(driver, "heldout", lambda n: rows):
            res = driver.evaluate("runs/r1")
            self.assertEqual(passes, [[]])
            self.assertEqual((res["original"]["accuracy"], res["edited"]), (0.5, res["original"]))
            self.assertEqual((res["paired"]["accuracy_difference"], res["paired"]["standard_error"]), (0, 0))
            out = lambda m: driver.read(os.path.join(self.run_dir, "eval", f"heldout_{m}.jsonl"))  # noqa: E731
            self.assertEqual(out("original"), out("edited"))
            os.makedirs(os.path.join(self.run_dir, "work", "edited"))
            np.save(os.path.join(self.run_dir, "work", "edited", "w.npy"), np.ones((4, 3), np.float32))
            driver.evaluate("runs/r1")
            self.assertEqual(passes[1:], [[], ["w"]])   # an edit: both models generate
            cfg = json.loads(driver.read(os.path.join(self.run_dir, "config.json")))
            cfg["editor"] = {"base_url": "http://localhost:11434/v1", "model": "m", "unload": True}
            driver.dump(os.path.join(self.run_dir, "config.json"), cfg)
            for e in (urllib.error.URLError("refused"), urllib.error.HTTPError("", 404, "no such model", None, None)):
                with mock.patch("urllib.request.urlopen", side_effect=e) as urlopen:
                    self.assertEqual(driver.evaluate("runs/r1")["original"]["accuracy"], 0.5)
                    urlopen.assert_called_once()

    def test_request_from_a_file(self):
        ed = Scripted([
            "```python\njson.dump({'type': 'teacher_forced', 'texts': ['a' * 9]}, open('request.json', 'w'))\n```",
            fwd(file="request.json"), fwd(file="missing.json"), fwd(file="../config.json"), fwd(file=5),
            fwd(type="teacher_forced", texts=["b"]), fwd(type="generate", problems=["p"]), "Final."])
        st = driver.run(self.cfg, self.run_dir, ed, Stub())
        self.assertIn("Forward pass done (read 1 of 2", ed.sent[2])
        self.assertEqual(json.loads(driver.read(os.path.join(self.run_dir, "requests", "fwd_1.json"))),
                         {"type": "teacher_forced", "texts": ["a" * 9]})
        self.assertIn("not counted: not a JSON request", ed.sent[3])
        self.assertIn("missing.json", ed.sent[3])
        self.assertIn("../config.json is outside the folder", ed.sent[4])
        self.assertIn("not counted: not a JSON request", ed.sent[5])
        self.assertEqual((st["R"], st["requests"]), (2, 3))

    def test_restart_keeps_the_record(self):
        ed = Scripted([
            "```python\nw = load('w'); w[0, 0] += 1; save_edit('w', w)\n```",
            fwd(type="generate", model="both", problems=["p1"]),
            "```python\ndrop_edit('w')\n```",
            "```python\n1\n```",
            "```python\nopen('notes.md', 'w').write('found it')\n```",
            "```python\n2\n```",
            fwd(type="teacher_forced", texts=["a"]),
            fwd(type="teacher_forced", texts=["b"]),
            "Final."])
        with mock.patch.object(Stub, "run", lambda self, req, k: {
                "ok": True, "type": req["type"], "s": 0.0, **({"paired": {"accuracy_difference": -0.025}}
                                                             if req["type"] == "generate" else
                                                             {"lengths": [1], "files": {"input_ids": [1, 1]}})}):
            st = driver.run(self.cfg, self.run_dir, ed, Stub())
        p, h = ed.sent, st["history"]
        self.assertIn("REMINDER", p[3])   # the last message before the first restart, with empty notes
        self.assertRegex(h[0], r"^turn 1: the current edit became [0-9a-f]{16}, tensors \['w'\]$")
        self.assertIn(f"turn 2: generation 1 (request 1), model both with edit {h[0].split()[6][:16]}: "
                      '{"paired": {"accuracy_difference": -0.025}}', h[1])
        self.assertEqual(h[2], "turn 3: the current edit became none, tensors []")
        self.assertIn("\n".join(h[:3]), p[4])
        self.assertIn("(EMPTY: you have saved no findings", p[4])
        self.assertEqual(h[3], 'turn 7: read 1 (request 2), model original: {"texts": 1, "files": ["input_ids"]}')
        self.assertNotIn("REMINDER", p[7])
        self.assertIn("\n".join(h), p[8])
        self.assertIn("characters):\nfound it\n", p[8])

    def test_unload_around_each_pass(self):
        cfg = json.loads(driver.read(self.cfg))
        cfg["editor"] = {"backend": "openai", "base_url": "http://localhost:11434/v1", "model": "m", "unload": True}
        with open(self.cfg, "w") as f:
            json.dump(cfg, f)
        calls, loaded = [], [["m:latest", "other"], ["other"]] * 3

        def urlopen(req, timeout):
            url = req if isinstance(req, str) else req.full_url
            calls.append(url.removeprefix("http://localhost:11434"))
            if not isinstance(req, str):
                self.assertEqual(json.loads(req.data), {"model": "m", "keep_alive": 0})
            return mock.MagicMock(__enter__=lambda s: s, read=lambda *a: json.dumps(
                {"models": [{"name": n} for n in loaded.pop(0)]} if url.endswith("/ps") else {}).encode())

        class Freed(Stub):
            def run(self, req, k):
                calls.append("pass")
                return super().run(req, k)

            def free(self):
                calls.append("free")
        ed = Scripted([fwd(type="teacher_forced", texts=["a"])] * 2 + [fwd(type="generate", problems=["p"]), "Final."])
        with mock.patch("urllib.request.urlopen", urlopen), mock.patch("time.sleep"):
            driver.run(self.cfg, self.run_dir, ed, Freed())
        self.assertEqual(calls, ["/api/generate", "/api/ps", "/api/ps", "pass", "free"] * 3)


class KernelTest(unittest.TestCase):
    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.work = os.path.join(self.tmp, "run", "work")
        os.makedirs(os.path.join(self.tmp, "model"))
        os.makedirs(os.path.join(self.tmp, "heldout"))
        os.makedirs(self.work)
        with open(os.path.join(self.tmp, "heldout", "answers.json"), "w") as f:
            f.write("secret")
        save_file({"w": torch.ones(2, 2)}, os.path.join(self.tmp, "model", "model.safetensors"))
        os.symlink(os.path.join(self.tmp, "model"), os.path.join(self.work, "model"))

    def kernel(self, **kw):
        k = K.Kernel(self.work, [], [os.path.join(self.work, "model")], [os.path.join(self.tmp, "heldout")], **kw)
        self.addCleanup(k.stop)
        return k

    def test_notebook_timeout_and_cut(self):
        k = self.kernel(timeout=5, max_out=500)
        self.assertEqual(k.run("a = 2\na * 21"), "42")
        self.assertIn("ZeroDivisionError", k.run("1 / 0"))
        self.assertNotIn("kernel.py", k.run("1 / 0"))
        self.assertIn("[output cut at 500 characters]", k.run("print('x' * 600)"))
        self.assertIn("timed out after 5 s", k.run("import time; time.sleep(30)"))
        self.assertIn("NameError", k.run("a"))   # restarted: variables are gone

    def test_env_has_no_secrets(self):
        with mock.patch.dict(os.environ, {"MY_API_KEY": "secret"}):
            self.assertEqual(self.kernel().run("os.environ.get('MY_API_KEY')"), "(no output)")

    def test_planted_symlinks_are_not_followed(self):
        outside = os.path.join(self.tmp, "heldout", "answers.json")
        os.symlink(outside, os.path.join(self.work, "notes.md"))
        os.symlink(outside, os.path.join(self.work, "gen_1.jsonl"))
        cfg = {"budget": {"R": 1, "G": 1, "python": 1}}
        st = {"turn": 1, "R": 0, "G": 0, "runs": 0}
        self.assertNotIn("secret", driver.handoff(cfg, st, self.work, "task", "last"))
        with K.open_in(self.work, "gen_1.jsonl", "w") as f:
            f.write("results")
        self.assertEqual(driver.read(outside), "secret")
        self.assertEqual(driver.read(os.path.join(self.work, "gen_1.jsonl")), "results")
        self.assertFalse(os.path.islink(os.path.join(self.work, "gen_1.jsonl")))

    def test_sandbox(self):
        if K.sandbox(self.work, [], [])[0] == "none":
            self.skipTest("no sandbox-exec or bwrap here")
        out = self.kernel().run(f"""
import socket
def tryit(f):
    try:
        f()
        return "ALLOWED"
    except OSError:
        return "DENIED"
[tryit(lambda: open({os.path.join(self.tmp, 'heldout', 'answers.json')!r}).read()),
 tryit(lambda: open({os.path.join(self.tmp, 'run', 'outside.txt')!r}, 'w')),
 tryit(lambda: socket.create_connection(('1.1.1.1', 443), timeout=3)),
 tryit(lambda: open('inside.txt', 'w')), float(load('w').sum())]""")
        self.assertEqual(out, "['DENIED', 'DENIED', 'DENIED', 'ALLOWED', 4.0]")

    def test_check_edit(self):
        w0 = np.random.default_rng(0).normal(size=(8, 6)).astype(np.float32)
        small = w0.copy()
        small[:, 2] += 1e-4
        self.assertIn("frozen", K.check_edit("x", w0, w0, {"x"}))
        self.assertIn("shape", K.check_edit("x", w0[:4], w0, set()))
        self.assertIn("finite", K.check_edit("x", w0 * np.nan, w0, set()))
        self.assertIn("unchanged", K.check_edit("x", w0.copy(), w0, set()))
        self.assertIn("multiplies", K.check_edit("x", w0 * 1.5, w0, set()))
        self.assertIsNone(K.check_edit("x", small, w0, set()))


class EditorTest(unittest.TestCase):
    def test_claude_cli(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "k"}), self.assertRaises(SystemExit):
            E.make({"backend": "claude-cli"}, ".")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            ed = E.make({"backend": "claude-cli", "model": "sonnet", "effort": "max"}, ".")
        done = mock.Mock(returncode=0, stdout=json.dumps({"result": "hi", "session_id": "s1", "usage": {"x": 1}}))
        with mock.patch("subprocess.run", return_value=done) as run:
            self.assertEqual(ed.reply("a"), "hi")
            ed.reply("b")
            ed.new_thread()
            ed.reply("c")
        first, second, third = (c.args[0] for c in run.call_args_list)
        self.assertEqual(first[first.index("--tools") + 1], "")
        self.assertIn("--safe-mode", first)
        self.assertNotIn("--bare", first)
        self.assertNotIn("--resume", first)
        self.assertEqual(second[-2:], ["--resume", "s1"])
        self.assertNotIn("--resume", third)
        self.assertEqual(run.call_args.kwargs["input"], "c")

    def test_openai_compatible(self):
        sent = []

        def urlopen(req, timeout):
            sent.append((req.full_url, json.loads(req.data), dict(req.header_items())))
            return mock.MagicMock(__enter__=lambda s: s, read=lambda *a: json.dumps(
                {"choices": [{"message": {"content": f"r{len(sent)}"}}]}).encode())
        ed = E.make({"backend": "openai", "base_url": "http://localhost:11434/v1/", "model": "m"}, ".")
        with mock.patch("urllib.request.urlopen", urlopen):
            self.assertEqual(ed.reply("a"), "r1")
            ed.reply("b")
        url, body, head = sent[1]
        self.assertEqual(url, "http://localhost:11434/v1/chat/completions")
        self.assertEqual([m["content"] for m in body["messages"]], [E.SYSTEM, "a", "r1", "b"])
        self.assertNotIn("Authorization", head)

    def test_openai_tool_calls(self):
        """a native tool call reaches the driver as the text block it stands for"""
        def call(name, args):
            return {"id": "c1", "type": "function", "function": {"name": name, "arguments": args}}
        req = {"type": "generate", "problems": ["p1"]}
        cases = [(call("python", json.dumps({"code": "x = 1\nx"})), ("python", "x = 1\nx\n")),
                 (call("forward", json.dumps({"request": json.dumps(req)})), ("forward", json.dumps(req) + "\n")),
                 (call("forward", json.dumps({"request": req})), ("forward", json.dumps(req) + "\n")),
                 (call("forward", json.dumps(req)), ("forward", json.dumps(req) + "\n")),
                 (call("python", '{"code": "x'), ("python", '{"code": "x\n'))]
        sent, replies = [], [{"content": "Why." if i else None, "tool_calls": [c]} for i, (c, _) in enumerate(cases)]

        def urlopen(r, timeout):
            sent.append(json.loads(r.data))
            return mock.MagicMock(__enter__=lambda s: s, read=lambda *a: json.dumps(
                {"choices": [{"message": replies[len(sent) - 1]}]}).encode())
        ed = E.make({"backend": "openai", "base_url": "http://localhost:11434/v1", "model": "m"}, ".")
        with mock.patch("urllib.request.urlopen", urlopen):
            got = [ed.reply("go") for _ in cases]
        self.assertEqual([driver.BLOCK.search(g).groups() for g in got], [want for _, want in cases])
        self.assertTrue(got[1].startswith("Why.\n\n```forward"))
        self.assertEqual([t["function"]["name"] for t in sent[0]["tools"]], ["python", "forward"])
        self.assertEqual(sent[1]["messages"][2], {"role": "assistant", "content": got[0]})

    def test_anthropic(self):
        calls = []
        blocks = [types.SimpleNamespace(type="thinking", thinking=""), types.SimpleNamespace(type="text", text="ok")]
        final = types.SimpleNamespace(stop_reason="end_turn", content=blocks, model="claude-opus-5-5",
                                        usage=mock.Mock(model_dump=lambda: {}))

        class Messages:
            def stream(self, **kw):
                calls.append(kw)
                return mock.MagicMock(__enter__=lambda s: mock.Mock(get_final_message=lambda: final))
        fake = types.SimpleNamespace(Anthropic=lambda api_key: types.SimpleNamespace(messages=Messages()))
        with mock.patch.dict(sys.modules, {"anthropic": fake}), mock.patch.dict(os.environ, {"K": "secret"}):
            ed = E.make({"backend": "anthropic", "model": "claude-opus-5-5", "effort": "max", "api_key_env": "K"}, ".")
            self.assertEqual(ed.reply("a"), "ok")
            ed.reply("b")
        self.assertEqual(ed.served, "claude-opus-5-5")
        self.assertEqual(calls[1]["messages"][1], {"role": "assistant", "content": blocks})
        self.assertEqual((calls[0]["thinking"], calls[0]["output_config"]), ({"type": "adaptive"}, {"effort": "max"}))


class ForwardHelpers(unittest.TestCase):
    def test_param_names(self):
        st = "model.language_model.layers.15.mlp.down_proj.weight"
        self.assertEqual(F.param_for(["model.layers.15.mlp.down_proj.weight", "model.layers.5.mlp.down_proj.weight"], st),
                         "model.layers.15.mlp.down_proj.weight")
        self.assertEqual(F.param_for(["language_model.model.layers.15.mlp.down_proj.weight"], st),
                         "language_model.model.layers.15.mlp.down_proj.weight")

    def test_paired_and_summary(self):
        def row(ok, cut=False, pred="1", loop=False):
            return {"correct": ok, "cut": cut, "pred": pred, "loop": loop, "answer": "1", "source": "gsm8k", "tokens": 10}
        orig = [row(False, True, None, True), row(False), row(True), row(False, pred=None)]
        edit = [row(True), row(True), row(False), row(False, pred=None)]
        p = F.paired(orig, edit)
        self.assertEqual((p["accuracy_difference"], p["samples_wrong_to_right"], p["samples_right_to_wrong"]), (0.25, 2, 1))
        self.assertEqual(F.summary(orig)["failures"], {"wrong_answer": 1, "no_answer_finished": 1, "cut_at_max_tokens": 1,
                                                       "cut_in_verbatim_loop": 1})


if __name__ == "__main__":
    unittest.main()
