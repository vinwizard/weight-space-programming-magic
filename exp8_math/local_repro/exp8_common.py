"""Shared by this folder's scripts and ../../edit_harness. Importing it puts ../code on the path, so that the importer
can then `import mathqa`, `st_numpy` or `apply_edit`. It also picks the held-out problems."""
import os
import random
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True   # keep ../code free of __pycache__
sys.path.insert(0, os.path.join(HERE, "..", "code"))
# mathqa imports this module, which is not in the repo; grading never calls it
sys.modules.setdefault("mcqa", types.SimpleNamespace(loop_signals=lambda t: {"repetitive_end": None}))


def gsm8k_gold(answer):
    return answer.split("####")[-1].strip().replace(",", "")


def heldout(n):
    """n MATH-500 + n GSM8K test problems (random.Random(0), so every score uses the same ones); n=None gives all"""
    from datasets import load_dataset
    m = [{"id": r["unique_id"], "source": "math500", "problem": r["problem"], "answer": r["answer"]}
         for r in load_dataset("HuggingFaceH4/MATH-500", split="test")]
    g = [{"id": f"gsm8k_test_{i}", "source": "gsm8k", "problem": r["question"], "answer": gsm8k_gold(r["answer"])}
         for i, r in enumerate(load_dataset("openai/gsm8k", "main", split="test"))]
    if n is None:
        return m + g
    rng = random.Random(0)
    return [s[i] for s in (m, g) for i in sorted(rng.sample(range(len(s)), n))]
