"""Extract plain text from Word .docx (paragraphs + tables)."""

from __future__ import annotations

from pathlib import Path


def read_docx_as_plain_text(path: Path) -> str:
    """
    Load human-readable text from a ``.docx`` file.

    Uses ``python-docx``: body paragraphs and table cells (rows joined with `` | ``).
    """
    from docx import Document

    doc = Document(str(path))
    lines: list[str] = []

    for p in doc.paragraphs:
        t = p.text
        if t.strip():
            lines.append(t.rstrip())

    for table in doc.tables:
        for row in table.rows:
            cells = []
            for cell in row.cells:
                cells.append(" ".join(cell.text.split()))
            line = " | ".join(cells).strip()
            if line:
                lines.append(line)

    return "\n".join(lines)
