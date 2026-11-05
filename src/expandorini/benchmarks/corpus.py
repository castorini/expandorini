"""Lazy corpus access, independent of a benchmark's queries and judgments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from expandorini.retrieval.base import Searcher


@dataclass(frozen=True)
class Document:
    """A document's ID, retrieval-ready text, and optional separate title."""

    docid: str
    text: str
    title: str | None = None


def _join_title(title: str | None, text: str) -> str:
    return "\n".join(part for part in (title, text) if part) if title != text else text


@dataclass(frozen=True, kw_only=True)
class Corpus(ABC):
    """Collection identity and access contract; construction performs no I/O.

    ``indexes`` maps backend names (e.g. ``pyserini`` or ``castorini``) to
    prebuilt-index names or local paths. Missing document lookups return None;
    unavailable capabilities and loading errors raise explicitly.
    """

    name: str
    title: str = ""
    indexes: Mapping[str, str] = field(default_factory=dict)
    language: str | None = None

    def index_for(self, kind: str) -> str:
        index = self.indexes.get(kind)
        if not index:
            available = ", ".join(sorted(key for key, value in self.indexes.items() if value)) or "none"
            raise ValueError(f"corpus {self.name!r} has no {kind!r} index; available backends: {available}")
        return os.path.expandvars(index)

    @abstractmethod
    def iter_documents(self) -> Iterator[Document]:
        """Iterate documents without materializing the entire collection."""
        raise NotImplementedError

    @abstractmethod
    def get_document(self, docid: str) -> Document | None:
        """Return a document, or None when the ID is absent."""
        raise NotImplementedError


def _ir_document(record: Any) -> Document:
    title = getattr(record, "title", None)
    if title is not None and not isinstance(title, str):
        raise ValueError("ir_datasets document title must be a string")
    default_text = getattr(record, "default_text", None)
    if callable(default_text):
        # ir_datasets document types define their own title/body composition.
        text = default_text()
    else:
        text = next(
            (value for field in ("text", "contents", "body", "abstract")
             if isinstance(value := getattr(record, field, None), str)),
            None,
        )
        if text is None and title is None:
            raise ValueError("ir_datasets document has no supported text or title field")
        text = _join_title(title, text or "")
    if not isinstance(text, str):
        raise ValueError("ir_datasets document text must be a string")
    return Document(docid=str(record.doc_id), text=text, title=title)


@dataclass(frozen=True, kw_only=True)
class IRDatasetsCorpus(Corpus):
    """Documents from an ir_datasets ID, resolved only on first access.

    Document ``default_text()`` supplies dataset-specific text composition when
    available. Otherwise, title and the first text/contents/body/abstract field
    are joined with a newline. The title is also retained separately.
    """

    dataset_id: str

    @cached_property
    def _dataset(self):
        if not self.dataset_id:
            raise ValueError(f"corpus {self.name!r} needs an ir_datasets ID")
        try:
            import ir_datasets
        except ImportError as exc:
            raise RuntimeError("ir_datasets corpus access needs the 'datasets' extra") from exc
        dataset = ir_datasets.load(self.dataset_id)
        if not dataset.has_docs():
            raise NotImplementedError(f"ir_datasets entry {self.dataset_id!r} has no documents")
        return dataset

    @cached_property
    def _store(self):
        return self._dataset.docs_store()

    def iter_documents(self) -> Iterator[Document]:
        for record in self._dataset.docs_iter():
            yield _ir_document(record)

    def get_document(self, docid: str) -> Document | None:
        store = self._store
        try:
            record = store.get(str(docid))
        except KeyError:
            return None
        return _ir_document(record) if record is not None else None


@dataclass(frozen=True, kw_only=True)
class JsonlCorpus(Corpus):
    """Stream a local UTF-8 JSONL collection; lookup performs a linear scan.

    Each nonblank line must be an object with ``docid`` (or ``id``), a string
    ``text`` (or ``contents``), and/or an optional string ``title``. IDs may be
    strings or integers. ``docid`` and ``text`` take precedence over their aliases.
    Title and body are joined with a newline in Document.text; title is also
    available separately. A title-only document is supported. Malformed rows
    raise with the file and line number rather than being silently skipped.
    """

    path: Path | str

    def iter_documents(self) -> Iterator[Document]:
        path = Path(os.path.expandvars(str(self.path))).expanduser()
        with path.open(encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object")
                    docid = row.get("docid", row.get("id"))
                    if isinstance(docid, bool) or not isinstance(docid, (str, int)) or str(docid) == "":
                        raise ValueError("expected a nonempty string or integer docid/id")
                    title = row.get("title")
                    text = row.get("text", row.get("contents", ""))
                    if title is not None and not isinstance(title, str):
                        raise ValueError("title must be a string")
                    if not isinstance(text, str):
                        raise ValueError("text/contents must be a string")
                    if "text" not in row and "contents" not in row and title is None:
                        raise ValueError("expected text, contents, or title")
                    document = Document(str(docid), _join_title(title, text), title)
                except ValueError as exc:
                    raise ValueError(f"{path}:{lineno}: {exc}") from exc
                yield document

    def get_document(self, docid: str) -> Document | None:
        wanted = str(docid)
        return next((doc for doc in self.iter_documents() if doc.docid == wanted), None)


@dataclass(frozen=True, kw_only=True)
class IndexedCorpus(Corpus):
    """Document lookup through an existing searcher; bulk iteration is unavailable.

    Supply ``searcher`` to reuse a configured instance, or ``searcher_kind`` to
    construct one lazily from the matching index reference on first lookup.
    """

    searcher_kind: str = "pyserini"
    searcher: Searcher | None = field(default=None, repr=False, compare=False)

    @cached_property
    def _searcher(self) -> Searcher:
        if self.searcher is not None:
            return self.searcher
        from expandorini.retrieval import create_searcher

        return create_searcher(kind=self.searcher_kind, index=self.index_for(self.searcher_kind))

    def iter_documents(self) -> Iterator[Document]:
        raise NotImplementedError(
            f"corpus {self.name!r} exposes an index only; configure a raw corpus source to iterate documents"
        )

    def get_document(self, docid: str) -> Document | None:
        text = self._searcher.doc(str(docid))
        return Document(str(docid), text) if text is not None else None
