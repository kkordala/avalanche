"""Save every figure in the notebooks to results/figures/<notebook number>_figures/.

The figures are read from the saved cell outputs, so run the notebooks first.
Each file is named after the subsection the figure is in, e.g. 01_figures/4.4_danger_level_per_season.png;
a second figure in the same subsection gets a suffix (_2, _3, ...).

Usage:
    python src/export_figures.py                    # all notebooks in notebooks/
    python src/export_figures.py 01_EDA 03_overlap  # only these notebooks
"""
import argparse
import base64
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / 'notebooks'
FIGURES = ROOT / 'results' / 'figures'
FORMATS = {'image/png': 'png', 'image/jpeg': 'jpg', 'image/svg+xml': 'svg'}


def slug(heading):
    """'### 4.4 Danger level per season' -> '4.4_danger_level_per_season'"""
    text = heading.lstrip('#').strip().lower()
    text = re.sub(r'(?<!\d)\.|\.(?!\d)', ' ', text)   # keep only the dot in section numbers like 4.4
    text = re.sub(r'[^\w.]+', '_', text)
    return text.strip('_.') or 'figure'


def figures(nb):
    """Yield (subsection heading, format, data) for every image output, in notebook order."""
    heading = 'figure'
    for cell in nb.cells:
        if cell.cell_type == 'markdown':
            for line in cell.source.splitlines():
                if line.startswith('#'):
                    heading = line
        elif cell.cell_type == 'code':
            for out in cell.get('outputs', []):
                for mime, ext in FORMATS.items():
                    if mime in out.get('data', {}):
                        yield heading, ext, out['data'][mime]
                        break


def export(path):
    nb = nbformat.read(path, as_version=4)
    out_dir = FIGURES / f"{path.stem.split('_')[0]}_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob('*'):          # replace the previous export
        if old.suffix.lstrip('.') in FORMATS.values():
            old.unlink()

    counts = {}
    for heading, ext, data in figures(nb):
        name = slug(heading)
        counts[name] = counts.get(name, 0) + 1
        file = out_dir / f"{name}{'' if counts[name] == 1 else f'_{counts[name]}'}.{ext}"
        if ext == 'svg':
            file.write_text(data if isinstance(data, str) else ''.join(data), encoding='utf-8')
        else:
            file.write_bytes(base64.b64decode(data))
    n = sum(counts.values())
    print(f'{path.name}: {n} figures -> {out_dir.relative_to(ROOT)}')
    if n == 0:
        print('  no figure outputs found - run the notebook first')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('notebooks', nargs='*', help='notebook names (default: all in notebooks/)')
    args = parser.parse_args()
    paths = ([NOTEBOOKS / (n if n.endswith('.ipynb') else f'{n}.ipynb') for n in args.notebooks]
             or sorted(NOTEBOOKS.glob('*.ipynb')))
    for path in paths:
        export(path)


if __name__ == '__main__':
    main()
