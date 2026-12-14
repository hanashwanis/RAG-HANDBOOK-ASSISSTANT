"""Load documents and split them into heading-aware, overlapping chunks."""
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

MAX_CHARS = 900
OVERLAP = 150


@dataclass(frozen=True)
class Chunk:
    source: str   # file name
    section: str  # nearest heading, or page number for PDFs
    text: str


def _windows(text: str) -> list[str]:
    """Pack paragraphs into windows of at most MAX_CHARS, carrying a small overlap."""
    pieces: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        while len(para) > MAX_CHARS:
            cut = para.rfind(" ", OVERLAP + 1, MAX_CHARS)
            cut = cut if cut > 0 else MAX_CHARS
            pieces.append(para[:cut].strip())
            para = para[cut - OVERLAP:].strip()
        if para:
            pieces.append(para)

    out: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > MAX_CHARS:
            out.append(current)
            tail = current[-OVERLAP:]
            current = tail[tail.find(" ") + 1:] if len(tail) + len(piece) + 2 <= MAX_CHARS else ""
        current = f"{current}\n\n{piece}" if current else piece
    if current:
        out.append(current)
    return out


def _sections(path: Path) -> list[tuple[str, str]]:
    if path.suffix.lower() == ".pdf":
        pages = PdfReader(path).pages
        return [(f"page {n}", p.extract_text() or "") for n, p in enumerate(pages, 1)]
    sections, heading, lines = [], path.stem, []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"#{1,6}\s+(.*)", line)
        if match:
            sections.append((heading, "\n".join(lines)))
            heading, lines = match.group(1).strip(), []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines)))
    return sections


def load_chunks(docs_dir: Path) -> list[Chunk]:
    chunks = []
    for path in sorted(docs_dir.rglob("*")):
        if path.suffix.lower() not in {".md", ".txt", ".pdf"}:
            continue
        for section, body in _sections(path):
            chunks += [Chunk(path.name, section, w) for w in _windows(body)]
    return chunks
