"""Download Qwen/Qwen3.5-0.8B (the revision code/apply_edit.py names) and build weights/base, the text-only model the
experiment edited: the language-model tensors of the release (names unchanged, model.language_model.*) with the
config files of ../base_model/Qwen3.5-0.8B-text.   python download.py"""
import os
import shutil

from huggingface_hub import snapshot_download

from exp8_common import HERE  # puts ../code on the path
import st_numpy as S

REPO, REV = "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"
TEXT = os.path.join(HERE, "..", "base_model", "Qwen3.5-0.8B-text")
HF, BASE = os.path.join(HERE, "weights", "hf"), os.path.join(HERE, "weights", "base")

if __name__ == "__main__":
    snapshot_download(REPO, revision=REV, local_dir=HF, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
    shutil.copytree(TEXT, BASE, dirs_exist_ok=True)
    shutil.copy(os.path.join(HF, "tokenizer.json"), BASE)
    src = os.path.join(HF, "model.safetensors-00001-of-00001.safetensors")
    names = [n for n in S.read_header(src)[0] if n.startswith("model.language_model.")]
    S.save(os.path.join(BASE, "model.safetensors"), S.load(src, names), {"format": "pt"})
    print(f"{len(names)} language-model tensors -> {BASE}")
