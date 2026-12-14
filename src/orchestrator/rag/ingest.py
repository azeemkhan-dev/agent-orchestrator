"""Build a persistent hybrid index from a folder of .txt, .md and .pdf files."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from qdrant_client import QdrantClient

from orchestrator.rag.embeddings import Embedder
from orchestrator.rag.index import Document, HybridIndex

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst"}


def read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


SkipHandler = Callable[[Path, str], None]


def load_documents(folder: Path, on_skip: SkipHandler | None = None) -> list[Document]:
    docs: list[Document] = []
    root = folder.resolve()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        suffix = path.suffix.lower()
        try:
            if suffix in TEXT_SUFFIXES:
                text = path.read_text(encoding="utf-8", errors="replace")
            elif suffix == ".pdf":
                text = read_pdf(path)
            else:
                continue
        except Exception as exc:  # one unreadable file should not stop the ingest
            if on_skip:
                on_skip(path, f"{type(exc).__name__}: {exc}")
            continue
        if text.strip():
            rel = path.relative_to(root).as_posix()
            docs.append(Document(id=rel, text=text, meta={"source": rel}))
        elif on_skip:
            on_skip(path, "no extractable text")
    return docs


def build_index(
    folder: Path, index_dir: Path, embedder: Embedder,
    chunk_size: int = 200, chunk_overlap: int = 40,
    on_skip: Callable[[Path, str], None] | None = None,
) -> HybridIndex:
    """(Re)build the index in `index_dir` from every supported file under `folder`."""
    docs = load_documents(folder, on_skip)
    if not docs:
        raise ValueError(f"no .txt, .md or .pdf files with text found in {folder}")
    qdrant_dir = index_dir / "qdrant"
    if (index_dir / "index.json").exists():
        (index_dir / "index.json").unlink()
    client = QdrantClient(path=str(qdrant_dir))
    if client.collection_exists("chunks"):
        client.delete_collection("chunks")
    index = HybridIndex(embedder, client=client, chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap)
    index.add(docs)
    index.save(index_dir)
    client.close()
    return index
