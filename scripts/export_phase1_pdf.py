from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[1]
REPORT_MD = ROOT / 'docs' / 'relatorio_fase1.md'
OUTPUT_PDF = ROOT / 'Entregaveis_Fase1.pdf'
FIGURES = [
    ROOT / 'reports' / 'cm_logreg.png',
    ROOT / 'reports' / 'cm_rf.png',
    ROOT / 'reports' / 'roc_logreg.png',
    ROOT / 'reports' / 'roc_rf.png',
    ROOT / 'reports' / 'feature_importance_rf.png',
    ROOT / 'models' / 'confusion_matrix.png',
]


def _read_markdown_lines() -> list[tuple[str, str]]:
    lines: list[tuple[str, str]] = []
    for raw_line in REPORT_MD.read_text(encoding='utf-8').splitlines():
        line = raw_line.rstrip()
        if not line:
            lines.append(('blank', ''))
            continue
        if line.startswith('# '):
            lines.append(('h1', line[2:].strip()))
            continue
        if line.startswith('## '):
            lines.append(('h2', line[3:].strip()))
            continue
        if line.startswith('### '):
            lines.append(('h3', line[4:].strip()))
            continue
        if line.startswith('- '):
            lines.append(('bullet', line[2:].strip()))
            continue
        lines.append(('text', line))
    return lines


def _wrapped_chunks(kind: str, content: str) -> list[tuple[str, str]]:
    if kind == 'blank':
        return [(kind, content)]

    width = 92
    if kind == 'bullet':
        wrapped = textwrap.wrap(content, width=width - 4, break_long_words=False, break_on_hyphens=False)
        if not wrapped:
            return [('bullet', '')]
        chunks = [('bullet', f'- {wrapped[0]}')]
        chunks.extend(('text', f'  {part}') for part in wrapped[1:])
        return chunks

    wrapped = textwrap.wrap(content, width=width, break_long_words=False, break_on_hyphens=False)
    if not wrapped:
        return [(kind, '')]
    return [(kind if index == 0 else 'text', part) for index, part in enumerate(wrapped)]


def _draw_text_pages(pdf: PdfPages) -> None:
    fig = None
    ax = None
    y = 0.95

    def new_page() -> tuple[plt.Figure, plt.Axes, float]:
        page = plt.figure(figsize=(8.27, 11.69))
        axis = page.add_axes([0.06, 0.04, 0.88, 0.92])
        axis.axis('off')
        return page, axis, 0.95

    def flush_page(current_fig: plt.Figure | None) -> None:
        if current_fig is not None:
            pdf.savefig(current_fig)
            plt.close(current_fig)

    style = {
        'h1': {'fontsize': 18, 'weight': 'bold', 'gap': 0.040},
        'h2': {'fontsize': 14, 'weight': 'bold', 'gap': 0.032},
        'h3': {'fontsize': 12, 'weight': 'bold', 'gap': 0.028},
        'bullet': {'fontsize': 10, 'weight': 'normal', 'gap': 0.022},
        'text': {'fontsize': 10, 'weight': 'normal', 'gap': 0.022},
        'blank': {'fontsize': 10, 'weight': 'normal', 'gap': 0.012},
    }

    fig, ax, y = new_page()
    for kind, content in _read_markdown_lines():
        for wrapped_kind, wrapped_content in _wrapped_chunks(kind, content):
            cfg = style[wrapped_kind]
            if y < 0.07:
                flush_page(fig)
                fig, ax, y = new_page()
            if wrapped_kind != 'blank':
                ax.text(
                    0.0,
                    y,
                    wrapped_content,
                    fontsize=cfg['fontsize'],
                    fontweight=cfg['weight'],
                    va='top',
                    ha='left',
                    family='DejaVu Sans',
                )
            y -= cfg['gap']

    flush_page(fig)


def _draw_figure_pages(pdf: PdfPages) -> None:
    for image_path in FIGURES:
        if not image_path.exists():
            continue
        image = mpimg.imread(image_path)
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0.06, 0.06, 0.88, 0.86])
        ax.imshow(image)
        ax.axis('off')
        fig.suptitle(image_path.relative_to(ROOT).as_posix(), fontsize=12, fontweight='bold', y=0.97)
        pdf.savefig(fig)
        plt.close(fig)


def main() -> None:
    if not REPORT_MD.exists():
        raise SystemExit(f'Report markdown not found: {REPORT_MD}')

    with PdfPages(OUTPUT_PDF) as pdf:
        _draw_text_pages(pdf)
        _draw_figure_pages(pdf)

    print(f'PDF generated at: {OUTPUT_PDF}')


if __name__ == '__main__':
    main()