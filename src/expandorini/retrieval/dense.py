"""Dense retrieval adapter: pyserini FAISS indexes + a bi-encoder query encoder."""

from __future__ import annotations

from typing import Any

from expandorini.retrieval.base import Hit, Searcher


class _LastTokenEncoder:
    def __init__(self, model_name: str, device: str = "cpu", prefix: str | None = None, l2_norm: bool = True):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.device = device
        self.prefix = prefix or ""
        self.l2_norm = l2_norm
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).eval().to(device)

    def encode(self, text: str, max_length: int = 512):
        torch = self._torch
        enc = self.tok([self.prefix + text], padding=True, truncation=True,
                       max_length=max_length, return_tensors="pt").to(self.device)
        with torch.no_grad():
            vec = self.model(**enc).last_hidden_state[:, -1]
            if self.l2_norm:
                vec = torch.nn.functional.normalize(vec, p=2, dim=1)
        return vec.float().cpu().numpy()[0]


class DenseSearcher(Searcher):
    def __init__(
        self,
        index: str,
        *,
        encoder: str | None = None,
        device: str = "cpu",
        text_index: str | None = None,
        hydrate_k: int = 10,
        pooling: str = "cls",
        l2_norm: bool = False,
        encoder_class: str | None = None,
        prefix: str | None = None,
    ):
        if not encoder:
            raise ValueError("DenseSearcher needs an encoder (retrieval.encoder), e.g. a HF bi-encoder checkpoint")
        try:
            from pyserini.search.faiss import FaissSearcher
        except ImportError as exc:  # pragma: no cover - environment-dependent
            raise RuntimeError(
                "dense retrieval needs the pyserini extra (uv sync --extra pyserini) with faiss installed"
            ) from exc
        self.index = index
        self.encoder_name = encoder
        if pooling in ("last", "eos"):
            self._encoder = _LastTokenEncoder(encoder, device=device, prefix=prefix, l2_norm=l2_norm)
        else:
            try:
                from pyserini.search.faiss.__main__ import init_query_encoder
            except ImportError:
                # Only an absent helper may route here. A generic AutoQueryEncoder
                # mis-encodes prefix/pooling-sensitive checkpoints and retrieves the
                # wrong docs at ~0 nDCG, so any other failure must surface, not
                # silently degrade into that path.
                try:
                    from pyserini.encode import AutoQueryEncoder
                except ImportError:
                    from pyserini.search.faiss import AutoQueryEncoder
                self._encoder = AutoQueryEncoder(encoder, device=device, pooling=pooling, l2_norm=l2_norm)
            else:
                self._encoder = init_query_encoder(
                    encoder=encoder, encoder_class=encoder_class, tokenizer_name=None,
                    topics_name=None, encoded_queries=None, device=device,
                    max_length=512, pooling=pooling, l2_norm=l2_norm, prefix=prefix,
                )
        from pathlib import Path

        if Path(index).exists():
            self._searcher = FaissSearcher(index, self._encoder)
        else:
            self._searcher = FaissSearcher.from_prebuilt_index(index, self._encoder)
        self._text_searcher = None
        if text_index is not None:
            from expandorini.retrieval.pyserini_local import PyseriniSearcher

            self._text_searcher = PyseriniSearcher(text_index)
        self.hydrate_k = int(hydrate_k)


    def search(self, query: str, k: int = 100) -> list[Hit]:
        return self._to_hits(self._searcher.search(query, k=k))

    def doc(self, docid: str) -> str | None:
        if self._text_searcher is None:
            return None
        return self._text_searcher.doc(docid)

    def _to_hits(self, raw: Any) -> list[Hit]:
        hits = []
        for rank, hit in enumerate(raw, start=1):
            content = ""
            if self._text_searcher is not None and rank <= self.hydrate_k:
                content = self._text_searcher.doc(str(hit.docid)) or ""
            hits.append(Hit(docid=str(hit.docid), score=float(hit.score), content=content, rank=rank))
        return hits

    def info(self) -> dict[str, Any]:
        return {"class": type(self).__name__, "index": self.index, "encoder": self.encoder_name}
