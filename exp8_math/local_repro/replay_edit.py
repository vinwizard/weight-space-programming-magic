"""Rebuild the published p50c edit on weights/base with ../code/apply_edit.py (it checks the sha256 of every base and
rebuilt tensor against the evaluated checkpoint) -> weights/their_edit.   python replay_edit.py"""
import os
import shutil

from exp8_common import HERE  # puts ../code on the path
import apply_edit

BASE, OUT = os.path.join(HERE, "weights", "base"), os.path.join(HERE, "weights", "their_edit")

if __name__ == "__main__":
    shutil.copytree(BASE, OUT, ignore=shutil.ignore_patterns("model.safetensors"), dirs_exist_ok=True)
    apply_edit.main(os.path.join(BASE, "model.safetensors"), os.path.join(HERE, "..", "runs", "p50c", "edit"),
                    os.path.join(OUT, "model.safetensors"))
