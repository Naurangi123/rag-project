"""
Loaders turn raw source material into plain text plus a bit of metadata
(source filename, page number if applicable). Add a new `load_*` function
here for every new source type you need (URLs, DB rows, Notion, etc.).
"""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LoadedDocument:
    text: str
    source: str
    metadata: dict = field(default_factory=dict)


def load_txt(path: str | Path) -> LoadedDocument:
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    return LoadedDocument(text=text, source=path.name)


def load_pdf(path: str | Path) -> list[LoadedDocument]:
    """Returns one LoadedDocument per page so page numbers survive into metadata."""
    from pypdf import PdfReader

    path = Path(path)
    reader = PdfReader(str(path))
    docs = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(
                LoadedDocument(text=text, source=path.name, metadata={"page": i + 1})
            )
    return docs


def load_directory(dir_path: str | Path) -> list[LoadedDocument]:
    """Walks a directory and loads every .txt and .pdf file it finds."""
    dir_path = Path(dir_path)
    docs: list[LoadedDocument] = []
    for file_path in sorted(dir_path.rglob("*")):
        if file_path.suffix.lower() == ".txt":
            docs.append(load_txt(file_path))
        elif file_path.suffix.lower() == ".pdf":
            docs.extend(load_pdf(file_path))
    return docs


def load_string(text: str, source: str = "inline") -> LoadedDocument:
    """Useful for tests or feeding in text you already have in memory."""
    return LoadedDocument(text=text, source=source)
