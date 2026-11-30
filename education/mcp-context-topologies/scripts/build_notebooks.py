#!/usr/bin/env python3
"""Build .ipynb files from lightweight .nbpy sources.

Cell format:
    #%% md      -> markdown cell (lines below, '# ' prefix stripped)
    #%% code    -> code cell
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "_src"
OUT = ROOT / "notebooks"


def parse(text: str):
    cells, kind, buf = [], None, []

    def flush():
        if kind and buf:
            body = "\n".join(buf).strip("\n")
            if body.strip():
                cells.append((kind, body))

    for line in text.splitlines():
        if line.startswith("#%%"):
            flush()
            kind = line[3:].strip() or "code"
            buf = []
        else:
            buf.append(line)
    flush()
    return cells


def build(path: Path) -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = []
    for kind, body in parse(path.read_text()):
        if kind == "md":
            md = "\n".join(
                l[2:] if l.startswith("# ") else ("" if l.strip() == "#" else l)
                for l in body.splitlines()
            )
            nb.cells.append(nbf.v4.new_markdown_cell(md))
        else:
            nb.cells.append(nbf.v4.new_code_cell(body))
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    out = OUT / (path.stem + ".ipynb")
    nbf.write(nb, out)
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob("*.nbpy"))
    if len(sys.argv) > 1:
        files = [SRC / f"{a}.nbpy" for a in sys.argv[1:]]
    for f in files:
        o = build(f)
        print(f"built {o.name} ({len(nbf.read(o, as_version=4).cells)} cells)")
