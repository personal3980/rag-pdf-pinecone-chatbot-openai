"""Small, overlapping page chunks preserve readable source citations."""
from dataclasses import dataclass
from pathlib import Path
from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int
    text: str


def split_text(text: str, size: int = 3500, overlap: int = 350) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError('Require size > overlap >= 0.')
    text = text.strip()
    result = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        result.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return result


def read_chunks(directory: Path) -> list[Chunk]:
    files = sorted(directory.rglob('*.pdf'))
    if not files:
        raise ValueError(f'No PDF files found in {directory}')
    chunks = []
    for path in files:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(''):
            raise ValueError(f'Password-protected PDF: {path.name}')
        count_before = len(chunks)
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ''
            for part in split_text(text):
                chunks.append(Chunk(path.relative_to(directory).as_posix(), page_number, part))
        if len(chunks) == count_before:
            raise ValueError(f'No extractable text in {path.name}. Apply OCR before ingesting.')
    return chunks
