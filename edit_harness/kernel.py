"""The editor's persistent Python kernel (exp 8's, exp8_math/runs/p50c/message.txt:8): one child process that exec()s
every code block into the same globals, like a notebook. It runs confined: no network, writes only in its work folder, and
no reads of the home folder or the run's parent folder, except the work folder, the model, the practice problems and Python itself (macOS sandbox-exec; Linux bubblewrap).
check_edit() is the one copy of save_edit's refusal rules; the forward-pass tool applies it again before using an edit.
    child: python -I kernel.py <work dir> <frozen tensor names as JSON>"""
import ast
import contextlib
import glob
import hashlib
import io
import json
import os
import select
import shutil
import subprocess
import sys
import traceback

import numpy as np

PRELUDE = r'''
import glob, json, os, numpy as np, torch
from safetensors import safe_open
torch.set_grad_enabled(False)
np.set_printoptions(precision=4, suppress=True, linewidth=160)
_ST = {n: f for f in (safe_open(p, "pt") for p in sorted(glob.glob("model/*.safetensors"))) for n in f.keys()}
NAMES = sorted(_ST)
def load_original(name):   # a copy: an in-place change must never reach the memory-mapped original
    return _ST[name].get_tensor(name).to(torch.float32, copy=True)
def load(name):
    p = f"edited/{name}.npy"
    return torch.from_numpy(np.load(p)) if os.path.exists(p) else load_original(name)
def save_edit(name, t):
    assert name in _ST, f"unknown tensor {name}"
    w = torch.as_tensor(t, dtype=torch.float32).numpy()
    why = check_edit(name, w, load_original(name).numpy(), FROZEN)
    assert why is None, why
    os.makedirs("edited", exist_ok=True)
    np.save(f"edited/{name}.npy", w)
def drop_edit(name):
    os.remove(f"edited/{name}.npy")
def edited():
    return sorted(f[:-4] for f in os.listdir("edited")) if os.path.isdir("edited") else []
tok = None
if os.path.exists("model/tokenizer.json"):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("model/tokenizer.json")
'''


def check_edit(name, w, w0, frozen):
    """why save_edit refuses this tensor (None if it does not): frozen, another shape, non-finite, unchanged, or only a
    multiple of the original (whole-tensor rescaling)."""
    if name in frozen:
        return f"{name} is out of scope (frozen)"
    if w.shape != w0.shape:
        return f"{name}: shape {tuple(w.shape)}, expected {tuple(w0.shape)}"
    if not np.isfinite(w).all():
        return f"{name}: values that are not finite"
    d, w0 = w.astype(np.float64) - w0, w0.astype(np.float64)
    if not d.any():
        return f"{name}: unchanged (use drop_edit)"
    if np.linalg.norm(d - (d * w0).sum() / (w0 * w0).sum() * w0) <= 1e-3 * np.linalg.norm(d):
        return f"{name}: only multiplies the whole tensor by a constant"
    return None


def edit_hash(work):
    """sha256 of the current edit (names and bytes of work/edited/*.npy); '' when nothing is edited"""
    files = sorted(glob.glob(os.path.join(work, "edited", "*.npy")))
    h = hashlib.sha256()
    for p in files:
        with open(p, "rb") as f:
            h.update(os.path.basename(p).encode() + f.read())
    return h.hexdigest()[:16] if files else ""


def open_in(work, rel, mode="r"):
    """open work/rel without following a symlink the editor planted; writing replaces whatever is there"""
    if ".." in rel.split("/"):
        raise PermissionError(f"{rel} is outside the folder")
    fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY)
    try:
        *dirs, leaf = rel.split("/")
        for d in dirs:
            if "w" in mode:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(d, dir_fd=fd)
            fd, old = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd), fd
            os.close(old)
        flags = os.O_RDONLY | os.O_NOFOLLOW
        if "w" in mode:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(leaf, dir_fd=fd)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        return os.fdopen(os.open(leaf, flags, 0o644, dir_fd=fd), mode)
    finally:
        os.close(fd)


def sandbox(work, allow_read, deny_read):
    """(name, command prefix) that confines the kernel; ('none', []) when neither tool is installed"""
    allow = [os.path.realpath(p) for p in (work, *allow_read, sys.prefix, sys.base_prefix, __file__)]
    deny = [os.path.realpath(p) for p in (os.path.expanduser("~"), *deny_read)]
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        sub = lambda ps: " ".join(f'(subpath "{p}")' for p in ps)  # noqa: E731
        return "sandbox-exec", ["sandbox-exec", "-p", f"(version 1)(allow default)(deny network*)(deny file-write*)"
                                f"(allow file-write* {sub([allow[0], '/dev'])})(deny file-read-data {sub(deny)})"
                                f"(allow file-read-data {sub(allow)})"]
    if shutil.which("bwrap"):
        cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/", "/", "--dev", "/dev",
               "--proc", "/proc", "--tmpfs", "/tmp"]
        cmd += [x for p in deny for x in ("--tmpfs", p)] + [x for p in allow[1:] for x in ("--ro-bind", p, p)]
        return "bwrap", cmd + ["--bind", allow[0], allow[0]]
    return "none", []


class Kernel:
    """the parent's handle: run(code) -> output text; restarts the child after a timeout or a crash"""

    def __init__(self, work, frozen, allow_read=(), deny_read=(), timeout=900, max_out=10_000, log=os.devnull):
        self.work, self.frozen, self.timeout, self.max_out, self.log = work, list(frozen), timeout, max_out, log
        self.sandbox, self.prefix = sandbox(work, allow_read, deny_read)
        self.p = None

    def start(self):
        tmp = os.path.join(self.work, "tmp")   # the kernel's only writable places: its folder and this temp folder in it
        os.makedirs(tmp, exist_ok=True)
        self.err = open(self.log, "a")   # the kernel's stderr: C-level output and crashes
        self.p = subprocess.Popen(self.prefix + [sys.executable, "-I", os.path.abspath(__file__), self.work,
                                                 json.dumps(self.frozen)], env={**{k: v for k, v in os.environ.items() if k in ("PATH", "HOME")
                                                    or k.endswith("_NUM_THREADS")}, "TMPDIR": tmp},
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True)
        if self._read(300) != "ready":
            raise RuntimeError(f"the kernel did not start (see {self.log})")

    def _read(self, timeout):
        if not select.select([self.p.stdout], [], [], timeout)[0]:
            return None
        line = self.p.stdout.readline()
        return json.loads(line)["out"] if line else None

    def stop(self):
        if self.p:
            self.p.kill()
            self.p.wait()
            for f in (self.p.stdin, self.p.stdout, self.err):
                f.close()

    def run(self, code):
        if self.p is None:
            self.start()
        self.p.stdin.write(json.dumps({"code": code}) + "\n")
        self.p.stdin.flush()
        out = self._read(self.timeout)
        if out is None:
            why = f"timed out after {self.timeout} s" if self.p.poll() is None else f"stopped (exit {self.p.returncode})"
            self.stop()
            self.start()
            return f"[the kernel {why} and was restarted, so its variables are lost]"
        out = out.rstrip("\n")
        if len(out) > self.max_out:
            out = out[:self.max_out] + f"\n[output cut at {self.max_out:,} characters]"
        return out or "(no output)"


def child(work, frozen):
    reply = os.fdopen(os.dup(1), "w")   # the protocol channel; fd 1 (C-level prints) goes to the stderr log
    os.dup2(2, 1)
    os.chdir(work)
    g = {"__name__": "__main__", "check_edit": check_edit, "FROZEN": set(frozen)}
    exec(PRELUDE, g)
    print(json.dumps({"out": "ready"}), file=reply, flush=True)
    for line in sys.stdin:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:   # like a notebook cell: the value of a last expression is shown
                tree = ast.parse(json.loads(line)["code"])
                last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
                exec(compile(tree, "<block>", "exec"), g)
                if last is not None and (v := eval(compile(ast.Expression(last.value), "<block>", "eval"), g)) is not None:
                    print(repr(v))
            except BaseException as e:  # noqa: BLE001 - also exit() and KeyboardInterrupt: the kernel keeps running
                te = traceback.TracebackException.from_exception(e)
                te.stack = traceback.StackSummary.from_list([f for f in te.stack if f.filename != __file__])
                print("".join(te.format()), end="")
        print(json.dumps({"out": buf.getvalue()}), file=reply, flush=True)


if __name__ == "__main__":
    child(sys.argv[1], json.loads(sys.argv[2]))
