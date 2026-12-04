"""Bilingual, provenance-preserving corpus ingestion and chunking."""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .config import CorpusConfig
from .types import Chunk


@dataclass  # no slots=True: unsupported on Python 3.9 (the JupyterHub target)
class RawDocument:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class Corpus:
    """Load configured documents and expose reproducible character chunks."""

    def __init__(self, config: CorpusConfig):
        if config.chunk_overlap >= config.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.config = config
        self.documents: list[RawDocument] = []
        self.chunks: list[Chunk] = []

    def _selected_languages(self) -> list[str]:
        return ["en"] if self.config.retrieval_setting == "english_only" else ["en", "id"]

    def _iter_files(self) -> Iterable[tuple[str, Path]]:
        allowed = {suffix.lower() for suffix in self.config.allowed_extensions}
        for language in self._selected_languages():
            for configured_path in self.config.paths.get(language, []):
                path = Path(configured_path)
                candidates = [path] if path.is_file() else sorted(path.rglob("*")) if path.exists() else []
                for candidate in candidates:
                    # Skip hidden files and folders below a configured directory
                    # (e.g. JupyterHub's `.ipynb_checkpoints/<name>-checkpoint.csv`
                    # backup of every file opened in Jupyter). Left in, they were
                    # indexed as a second copy of every document: identical text,
                    # different chunk ids, so each abstract filled two top-k slots.
                    if path.is_dir() and any(part.startswith(".") for part in candidate.relative_to(path).parts):
                        continue
                    if candidate.is_file() and candidate.suffix.lower() in allowed:
                        yield language, candidate

    @staticmethod
    def _read_pdf(path: Path) -> list[RawDocument]:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError("PDF ingestion requires `python -m pip install pypdf`.") from exc
        pages = []
        for page_number, page in enumerate(PdfReader(str(path)).pages, start=1):
            pages.append(RawDocument(page.extract_text() or "", {"page_number": page_number}))
        return pages

    @staticmethod
    def _read_table(path: Path) -> list[RawDocument]:
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        csv.field_size_limit(10_000_000)  # default 131072 is too small for long abstract/passage text
        rows: list[RawDocument] = []
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row_number, row in enumerate(csv.DictReader(stream, delimiter=delimiter), start=2):
                text = "\n".join(f"{key}: {value}" for key, value in row.items() if value)
                provenance = {
                    key: value
                    for key, value in row.items()
                    if key in {"source_id", "document_id", "section_id", "page_number", "title", "tags"}
                    and value
                }
                rows.append(RawDocument(text, {"row_number": row_number, **provenance}))
        return rows

    def load_raw(self) -> list[RawDocument]:
        loaded: list[RawDocument] = []
        for language, path in self._iter_files():
            suffix = path.suffix.lower()
            if suffix == ".pdf":
                parts = self._read_pdf(path)
            elif suffix in {".csv", ".tsv"}:
                parts = self._read_table(path)
            else:
                parts = [RawDocument(path.read_text(encoding="utf-8"))]
            for part in parts:
                part.metadata.update({"source": str(path), "language": language})
                loaded.append(part)
        self.documents = loaded
        return loaded

    @staticmethod
    def _section_id(text: str, fallback: int) -> str:
        heading = next((line for line in text.splitlines() if re.match(r"^#{1,6}\s+", line)), None)
        return re.sub(r"\W+", "-", heading.lstrip("# ").lower()).strip("-") if heading else f"part-{fallback}"

    def chunk(self, documents: list[RawDocument] | None = None) -> list[Chunk]:
        source_documents = documents if documents is not None else self.documents
        step = self.config.chunk_size - self.config.chunk_overlap
        chunks: list[Chunk] = []
        for document_index, document in enumerate(source_documents):
            language = document.metadata.get("language")
            if language not in {"en", "id"}:
                raise ValueError(
                    "Every corpus document and chunk must have language='en' or language='id'"
                )
            normalized = re.sub(r"[ \t]+", " ", document.text).strip()
            for chunk_index, start in enumerate(range(0, len(normalized), step)):
                text = normalized[start : start + self.config.chunk_size].strip()
                if not text:
                    continue
                identity = f"{document.metadata.get('source')}:{document.metadata.get('page_number')}:{start}:{text}"
                chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
                metadata = {
                    **document.metadata,
                    "document_index": document_index,
                    "chunk_index": chunk_index,
                    "char_start": start,
                    "char_end": start + len(text),
                    "section_id": document.metadata.get("section_id") or self._section_id(text, chunk_index),
                }
                chunks.append(Chunk(id=chunk_id, text=text, language=language, metadata=metadata))
                if start + self.config.chunk_size >= len(normalized):
                    break
        self.chunks = chunks
        return chunks

    def build_index(self, retriever_type: str, **kwargs: Any):
        """Construct a registered retriever over the current chunks."""
        from .retrievers import RETRIEVER_REGISTRY

        if retriever_type not in RETRIEVER_REGISTRY:
            raise KeyError(f"Unknown retriever: {retriever_type}")
        return RETRIEVER_REGISTRY[retriever_type](self.chunks, **kwargs)

    to_vector_store = build_index
