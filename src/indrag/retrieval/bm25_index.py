"""True Okapi BM25 Sparse Index backed by `bm25s` + IndustrialTokenizer.

Replaces Wiii's PostgreSQL `ts_rank` (no corpus IDF, destructive regex) with
fast persisted BM25s preserving IP/CIDR, hex error codes, PLC models & protocols.
"""

from __future__ import annotations

import json
from pathlib import Path

import bm25s

from indrag.retrieval.tokenizer import IndustrialTokenizer
from indrag.schemas import Chunk


class IndustrialBM25Index:
    """Persisted Okapi BM25 index with industrial symbol preservation."""

    def __init__(self, index_dir: Path, k1: float = 1.5, b: float = 0.75):
        self.bm25_dir = Path(index_dir) / "bm25s"
        self.meta_path = self.bm25_dir / "chunk_ids.json"
        self.k1 = k1
        self.b = b
        self.tokenizer = IndustrialTokenizer(include_ascii_fold=True, expand_synonyms=False)
        self._retriever: bm25s.BM25 | None = None
        self._chunk_ids: list[str] = []

    def build(self, chunks: list[Chunk]) -> None:
        self.bm25_dir.mkdir(parents=True, exist_ok=True)
        self._chunk_ids = [c.chunk_id for c in chunks]
        corpus_tokens = self.tokenizer.tokenize_corpus([c.searchable_text for c in chunks])

        retriever = bm25s.BM25(k1=self.k1, b=self.b)
        if corpus_tokens:
            retriever.index(corpus_tokens, show_progress=False)
            retriever.save(str(self.bm25_dir))
        self.meta_path.write_text(
            json.dumps({"chunk_ids": self._chunk_ids}, ensure_ascii=False),
            encoding="utf-8",
        )
        self._retriever = retriever

    def load(self) -> None:
        if not self.meta_path.exists():
            raise FileNotFoundError(f"BM25 index not found at {self.bm25_dir}")
        self._chunk_ids = json.loads(self.meta_path.read_text(encoding="utf-8"))["chunk_ids"]
        if self._chunk_ids:
            self._retriever = bm25s.BM25.load(str(self.bm25_dir), load_corpus=False)

    def search(self, query: str, top_k: int = 30, expand_synonyms: bool = True) -> list[tuple[str, float]]:
        if self._retriever is None:
            self.load()
        if not self._chunk_ids or self._retriever is None:
            return []

        q_tokens = self.tokenizer.tokenize(query, expand_synonyms=expand_synonyms)
        if not q_tokens:
            return []

        k = min(top_k, len(self._chunk_ids))
        docs, scores = self._retriever.retrieve([q_tokens], k=k, show_progress=False)

        results: list[tuple[str, float]] = []
        for idx, score in zip(docs[0], scores[0]):
            s = float(score)
            if s > 0.0 and 0 <= int(idx) < len(self._chunk_ids):
                results.append((self._chunk_ids[int(idx)], s))
        return results
