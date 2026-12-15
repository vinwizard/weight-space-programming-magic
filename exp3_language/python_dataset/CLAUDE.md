# python_dataset/: rebuild the Python training text

Published evidence: do not edit. The text itself is other projects' code, so the release has a file list and the scripts
instead. How the list was recovered, and the 18.5 % that could not be identified: `../README.md`, "The Python training
text".

```
python_dataset/
  files.tsv                     every piece of the text in order: kind, package, version, path, hashes, length, position
  packages.txt                  package==version, files, characters, where it was found
  corpus_sha256.txt             hashes of the original python.txt and python_heldout.txt
  stats.json                    character counts of the original text
  rebuild_from_manifest.py      files.tsv + installed packages -> the text
  scripts/tinylm/data.py        normalize(): the normalization all three corpora share
  scripts/tinylm2/data_big.py   the original build script
```

| File | What it does | Runs here? |
|---|---|---|
| `rebuild_from_manifest.py` | `python rebuild_from_manifest.py <out_dir> <site-packages> [...]`. Finds each `kind=file` row by path and SHA-256, processes it with `data_big.py_one`, joins the results, and writes `python.txt` and `python_heldout.txt` (last 5,000,000 characters). Reports missing files and compares hashes. | Yes, with Python 3.10 and the packages of `packages.txt` installed. The whole-file hashes cannot match, because the unidentified rows are skipped. |
| `scripts/tinylm2/data_big.py` | `python data_big.py python\|romaji\|english [--workers N] [--out DIR]`. `py_one(path)` strips docstrings and comments with `ast.unparse` and normalizes. | Only as an import of the script above; as a command its input and output paths are placeholders. |
| `scripts/tinylm/data.py` | `normalize(text)`: lowercase, keep indentation, every other non-letter becomes a space. The rest builds the three 1M-character corpora of an earlier test (Shakespeare, Python, romaji). | Only as an import. |
