"""Turn the percent-format script `retail_analytics.py` into `retail_analytics.ipynb`.

Cells are split on `# %%` (code) and `# %% [markdown]` (markdown) markers,
so the analysis can be edited and diffed as plain Python.
Usage:  python notebooks/build_notebook.py
"""
from pathlib import Path

import nbformat

HERE = Path(__file__).parent
src = (HERE / "retail_analytics.py").read_text().splitlines()

cells, kind, buf = [], None, []


def flush():
    text = "\n".join(buf).strip("\n")
    if kind == "markdown":
        text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in text.splitlines())
        cells.append(nbformat.v4.new_markdown_cell(text))
    elif kind == "code" and text:
        cells.append(nbformat.v4.new_code_cell(text))


for line in src:
    if line.startswith("# %%"):
        flush()
        kind, buf = ("markdown" if "[markdown]" in line else "code"), []
    else:
        buf.append(line)
flush()

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbformat.write(nb, HERE / "retail_analytics.ipynb")
print(f"Wrote {len(cells)} cells")
