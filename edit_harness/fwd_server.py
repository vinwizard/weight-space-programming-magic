"""The forward-pass tool (exp 8's, exp8_math/runs/p50c/message.txt:10-16): the only way the editor can run the model.
  teacher_forced  read texts; per-token log-probs, top-k, hidden states, MLP activations (the input of down_proj)
  generate        answer practice problems with the evaluation's sampling, graded; "both" pairs original and edited
The editor's current edit (work/edited/*.npy) is swapped into the loaded model for the pass and swapped out after, so no
checkpoint is written. Reads use torch (MPS, CUDA or CPU); generation uses mlx-lm when installed (Mac), else torch."""
import glob
import importlib.util
import json
import math
import os
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp8_math", "code"))
sys.dont_write_bytecode = True   # keep ../exp8_math/code free of __pycache__
sys.modules.setdefault("mcqa", types.SimpleNamespace(loop_signals=lambda t: {"repetitive_end": None}))  # mathqa imports it
import mathqa as Q  # noqa: E402
from kernel import check_edit, open_in  # noqa: E402

MLX = importlib.util.find_spec("mlx_lm") is not None   # Mac: mlx-lm generates; elsewhere torch does


def param_for(names, st_name):
    """the runtime's name for a checkpoint tensor: model.language_model.layers.15.mlp.down_proj.weight is
    model.layers.15... in transformers and language_model.model.layers.15... in mlx-lm"""
    tail = st_name
    while tail:
        hits = [n for n in names if n == tail or n.endswith("." + tail)]
        if len(hits) == 1:
            return hits[0]
        tail = tail.partition(".")[2]
    raise KeyError(st_name)


def swap_torch(model, tensors):
    """put {checkpoint name: array} into a transformers model; returns what was there (to swap back)"""
    import torch
    params, old = dict(model.named_parameters()), {}
    for name, w in tensors.items():
        p = params[param_for(params, name)]
        old[name] = p.data.clone()
        p.data.copy_(torch.as_tensor(w).to(p.dtype))
    return old


def swap_mlx(model, tensors):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    params, old, new = dict(tree_flatten(model.parameters())), {}, []
    for name, w in tensors.items():
        k = param_for(params, name)
        old[name] = params[k]
        new.append((k, w if isinstance(w, mx.array) else mx.array(w).astype(params[k].dtype)))
    model.load_weights(new, strict=False)
    mx.eval(model.parameters())
    return old


def paired(orig, edit):
    """edited - original accuracy over the same items, with its standard error"""
    d = [int(e["correct"]) - int(o["correct"]) for o, e in zip(orig, edit)]
    n, m = len(d), sum(d) / len(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n) if n > 1 else float("nan")
    return {"items": n, "accuracy_difference": round(m, 4), "standard_error": round(se, 4),
            "samples_wrong_to_right": d.count(1), "samples_right_to_wrong": d.count(-1)}


def summary(recs):
    g = [r for r in recs if r["answer"] is not None]
    acc = lambda rs: round(sum(r["correct"] for r in rs) / len(rs), 4) if rs else None  # noqa: E731
    done = [r for r in g if not r["cut"]]
    return {"generations": len(recs), "graded": len(g), "accuracy": acc(g),
            "accuracy_by_source": {s: acc([r for r in g if r["source"] == s]) for s in sorted({r["source"] for r in g})},
            "mean_tokens": round(sum(r["tokens"] for r in recs) / len(recs)),
            "cut_share": round(sum(r["cut"] for r in recs) / len(recs), 4),
            "failures": {"wrong_answer": sum(not r["correct"] and r["pred"] is not None for r in done),
                         "no_answer_finished": sum(r["pred"] is None for r in done),
                         "cut_at_max_tokens": sum(r["cut"] for r in g),
                         "cut_in_verbatim_loop": sum(r["cut"] and r["loop"] for r in g)}}


class Server:
    def __init__(self, cfg, work):
        from transformers import AutoTokenizer
        self.cfg, self.work, self.lim, self.frozen = cfg, work, cfg["limits"], set(cfg["frozen"])
        self.model_dir = cfg["model_dir"]
        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        gc = json.load(open(os.path.join(self.model_dir, "generation_config.json")))
        self.eos = sorted({self.tok.eos_token_id} | set(np.atleast_1d(gc.get("eos_token_id", [])).tolist()))
        self.practice = {r["id"]: r for p in sorted(glob.glob(os.path.join(cfg["practice_dir"], "*.jsonl")))
                         for r in map(json.loads, open(p))}
        self.tm = self.mlx = None

    def originals(self, names):
        from safetensors import safe_open
        out = {}
        for p in sorted(glob.glob(os.path.join(self.model_dir, "*.safetensors"))):
            with safe_open(p, "pt") as f:
                out.update({n: f.get_tensor(n).float().numpy() for n in names if n in f.keys()})
        return out

    def edits(self):
        """the current edit, checked again like save_edit (an edit written around save_edit is refused here too)"""
        files = [os.path.basename(p)[:-4] for p in glob.glob(os.path.join(self.work, "edited", "*.npy"))]
        w0 = self.originals(files)
        out = {}
        for n in sorted(files):
            with open_in(self.work, f"edited/{n}.npy", "rb") as fh:
                out[n] = np.load(fh)
        for n, w in out.items():
            why = f"unknown tensor {n}" if n not in w0 else check_edit(n, w, w0[n], self.frozen)
            if why:
                raise ValueError(f"edit refused: {why}")
        return out

    def torch_model(self):
        if self.tm is None:
            import torch
            from transformers import AutoModelForCausalLM
            dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            self.tm = AutoModelForCausalLM.from_pretrained(self.model_dir, dtype=torch.bfloat16).to(dev).eval()
        return self.tm

    def free(self):
        """drop the loaded models, so that a local editor fits in memory; the next pass loads them again"""
        import gc
        import torch
        self.tm = self.mlx = None
        gc.collect()
        if MLX:
            import mlx.core as mx
            mx.clear_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        torch.cuda.empty_cache()   # does nothing without CUDA

    def run(self, req, k):
        """one forward pass; raises on a bad request or a failure (the driver does not count it)"""
        t, which = time.time(), req.get("model", "original")
        assert which in ("original", "edited", "both") and (which != "both" or req.get("type") == "generate"), \
            f"model must be original, edited or both (both only for generate), not {which!r}"
        edit = self.edits() if which != "original" else {}
        if req.get("type") == "teacher_forced":
            res = self.teacher_forced(req, edit, f"fwd_{k}")
        elif req.get("type") == "generate":
            missing = [i for i in req.get("problems", []) if i not in self.practice]
            assert not missing, f"no practice problems with the ids {missing[:5]}"
            rows = [self.practice[i] for i in req.get("problems", [])]
            rows += [{"id": f"prompt_{j}", "source": "prompt", "problem": p, "answer": None, "raw": True}
                     for j, p in enumerate(req.get("prompts", []))]
            models = ["original", "edited"] if which == "both" else [which]
            n = int(req.get("n", 1))
            assert rows and len(rows) * n * len(models) <= self.lim["gen_max"], \
                f"at most {self.lim['gen_max']} answers per pass (both models together)"
            res = self.generate([dict(r, sample=s) for r in rows for s in range(n)], models, edit,
                                min(int(req.get("max_tokens", self.lim["max_tokens"])), self.lim["max_tokens"]),
                                self.work, f"gen_{k}")
        else:
            raise ValueError('type must be "teacher_forced" or "generate"')
        return {"ok": True, "type": req["type"], "model": which, **res, "s": round(time.time() - t, 1)}

    def teacher_forced(self, req, edit, out):
        import torch
        m, ret, lim = self.torch_model(), req.get("return", {}), self.lim
        texts = req.get("texts") or [self.tok.apply_chat_template(c, tokenize=False, enable_thinking=req.get(
            "enable_thinking", False)) for c in req["chats"]]
        ids = [self.tok(x, add_special_tokens=False, return_tensors="pt").input_ids for x in texts]
        lens = [x.shape[1] for x in ids]
        hid, mlp, k = ret.get("hidden_states", []), ret.get("mlp_act", []), ret.get("topk", 0)
        red = ret.get("reduce", "none")
        assert len(ids) <= lim["tf_max_texts"] and max(lens) <= lim["tf_max_tokens"] and k <= 50 and \
            sum(lens) <= lim["tf_total_tokens"], "over the teacher-forced limits"
        assert red != "none" or not (hid or mlp) or sum(lens) <= lim["full_max_tokens"], \
            f'per-token states for at most {lim["full_max_tokens"]} tokens per pass: use "reduce"'

        def last(a):   # "none": every token; "mean": the mean over the text; "last:K": the mean over its last K tokens
            return a if red == "none" else a.mean(0) if red == "mean" else a[-int(red.split(":")[1]):].mean(0)
        acts, res = {}, {}
        add = lambda key, t: res.setdefault(key, []).append(t.cpu().numpy())  # noqa: E731
        hooks = [m.model.layers[l].mlp.down_proj.register_forward_hook(
            lambda _m, i, _o, l=l: acts.__setitem__(l, i[0][0])) for l in mlp]
        old = swap_torch(m, edit)
        try:
            with torch.no_grad():
                for x in ids:
                    x = x.to(m.device)
                    o = m.model(x, output_hidden_states=bool(hid))
                    h, n, lps, tops = o.last_hidden_state[0], x.shape[1], [], []
                    for i in range(0, n, 1024):   # the full-vocabulary logits of a long text do not fit in memory
                        lp = torch.log_softmax(m.lm_head(h[i:i + 1024]).float(), -1)
                        j = min(i + 1024, n - 1) - i
                        lps.append(lp[:j].gather(-1, x[0, i + 1:i + 1 + j, None])[:, 0])
                        tops.append(lp.topk(k, -1) if k else None)
                    add("input_ids", x[0])
                    if ret.get("token_logprobs"):
                        add("token_logprobs", torch.cat(lps))
                    if k:
                        add("topk_logprobs", torch.cat([v for v, _ in tops]))
                        add("topk_ids", torch.cat([t for _, t in tops]))
                    for l in hid:
                        add(f"hidden_{l}", last(o.hidden_states[l][0].float()))
                    for l in mlp:
                        add(f"mlp_{l}", last(acts[l].float()))
        finally:
            for hk in hooks:
                hk.remove()
            swap_torch(m, old)
        files = {}
        for key, a in res.items():   # per-token arrays right-padded (ids with -1, values with NaN); reduced ones stacked
            if red == "none" or not key.startswith(("hidden_", "mlp_")):
                pad = np.full((len(a), max(map(len, a)), *a[0].shape[1:]), -1 if key.endswith("ids") else np.nan,
                              a[0].dtype)
                for i, r in enumerate(a):
                    pad[i, :len(r)] = r
                a = pad
            with open_in(self.work, f"{out}/{key}.npy", "wb") as fh:
                np.save(fh, np.asarray(a))
            files[key] = list(np.shape(a))
        with open_in(self.work, f"{out}/meta.json", "w") as fh:
            json.dump({"lengths": lens, "reduce": red, "files": files}, fh)
        return {"lengths": lens, "files": files, "results": out + "/"}

    def generate(self, rows, models, edit, cap, folder, prefix):
        prompts = [self.tok.apply_chat_template([{"role": "user", "content": r["problem"] if r.get("raw") else
                                                  Q.build_prompt(r["problem"])}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=True) for r in rows]
        prompts = [self.tok(p, add_special_tokens=False).input_ids for p in prompts]
        out, recs = {}, {}
        for which in models:
            gen = self.gen_mlx if MLX else self.gen_torch
            same = which == "edited" and not edit and "original" in recs   # same weights, same seed: same answers
            got = [] if same else gen(prompts, cap, edit if which == "edited" else {})
            recs[which] = recs["original"] if same else []
            for r, (toks, cut) in zip(rows, got):
                text = self.tok.decode(toks)
                pred = Q.extract(text)[0]
                recs[which].append({**r, "text": text, "tokens": len(toks), "cut": cut, "pred": pred,
                                    "correct": bool(r["answer"] is not None and Q.is_correct(pred, r["answer"])),
                                    "loop": bool(Q.loop_signals(text)["verbatim_loop_end"])})
            path = f"{prefix}_{which}.jsonl" if len(models) > 1 else f"{prefix}.jsonl"
            with open_in(folder, path, "w") as f:
                f.writelines(json.dumps(x) + "\n" for x in recs[which])
            out[which] = summary(recs[which])
        if len(models) > 1:
            out["paired"] = paired(recs["original"], recs["edited"])
        return out if len(models) > 1 else out[models[0]]

    def gen_mlx(self, prompts, cap, edit):
        """mlx-lm batch generation, as exp8_math/local_repro/score.py (a new generator every 64 prompts: Metal limit)"""
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.generate import BatchGenerator
        from mlx_lm.sample_utils import make_logits_processors, make_sampler
        if self.mlx is None:
            mt = self.cfg.get("mlx_model_type")
            self.mlx = load(self.model_dir, model_config={"model_type": mt} if mt else {})[0]
        s, got = self.cfg["sampling"], {}
        old = swap_mlx(self.mlx, edit)
        mx.random.seed(self.cfg["seed"])
        try:
            for c in range(0, len(prompts), 64):
                g = BatchGenerator(self.mlx, max_tokens=cap, stop_tokens=[[t] for t in self.eos],
                                   sampler=make_sampler(temp=s["temperature"], top_p=s["top_p"], top_k=s["top_k"]),
                                   logits_processors=make_logits_processors(presence_penalty=s["presence_penalty"],
                                                                            presence_context_size=cap),
                                   completion_batch_size=self.cfg.get("batch", 32))
                uids = dict(zip(g.insert(prompts[c:c + 64]), range(c, c + 64)))
                toks = {u: [] for u in uids}
                while responses := g.next_generated():
                    for r in responses:
                        if r.finish_reason != "stop":
                            toks[r.uid].append(r.token)
                        if r.finish_reason is not None:
                            got[uids[r.uid]] = (toks[r.uid], r.finish_reason == "length")
                g.close()
                mx.clear_cache()
        finally:
            swap_mlx(self.mlx, old)
        return [got[i] for i in range(len(prompts))]

    def gen_torch(self, prompts, cap, edit):
        """the fallback without mlx (Linux/CUDA): HF generate with the same sampling and a presence penalty"""
        import torch
        m, s, got, b = self.torch_model(), self.cfg["sampling"], [], self.cfg.get("batch", 32)
        old = swap_torch(m, edit)
        torch.manual_seed(self.cfg["seed"])
        try:
            for c in range(0, len(prompts), b):
                batch = prompts[c:c + b]
                width = max(map(len, batch))
                x = torch.tensor([[self.eos[0]] * (width - len(p)) + p for p in batch], device=m.device)
                mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in batch], device=m.device)
                def pen(ids, sc):   # presence penalty over the generated tokens, as mlx-lm's
                    seen = torch.zeros_like(sc, dtype=torch.bool).scatter_(1, ids[:, width:], True)
                    return sc - s["presence_penalty"] * seen
                y = m.generate(input_ids=x, attention_mask=mask, max_new_tokens=cap, do_sample=True,
                               temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"],
                               logits_processor=[pen], eos_token_id=self.eos, pad_token_id=self.eos[0])
                for row in y[:, width:].tolist():
                    stop = next((i for i, t in enumerate(row) if t in self.eos), None)
                    got.append((row[:stop] if stop is not None else row, stop is None and len(row) == cap))
        finally:
            swap_torch(m, old)
        return got
