"""In-Process FAISS + SQLite Knowledge Store (Zero External DB Overhead).

Replaces Wiii's Postgres/pgvector + MinIO + Qdrant stack with a deterministic,
sub-5ms single-directory offline store (`index.faiss` + `store.sqlite` + `manifest.json`).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import faiss
import numpy as np

from indrag.schemas import Chunk, ParentChunk


class LocalVectorStore:
    """Persisted FAISS cosine-similarity index paired with SQLite chunk/parent metadata."""

    def __init__(self, index_dir: Path):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.faiss_path = self.index_dir / "index.faiss"
        self.db_path = self.index_dir / "store.sqlite"
        self.manifest_path = self.index_dir / "manifest.json"
        self.sparse_path = self.index_dir / "sparse_index.json"

        self._faiss_index: faiss.Index | None = None
        self._chunk_ids: list[str] = []
        self._sparse_inverted: dict[int, list[tuple[int, float]]] = {}
        self._doc_sources: dict[str, str] = {}
        self._conn: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._init_schema(self._conn)
        return self._conn

    @staticmethod
    def _init_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS parents (
                parent_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                doc_title TEXT NOT NULL,
                page_start INTEGER NOT NULL,
                page_end INTEGER NOT NULL,
                heading TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT UNIQUE NOT NULL,
                parent_id TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                doc_title TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                page_number INTEGER NOT NULL,
                heading TEXT NOT NULL,
                content_type TEXT NOT NULL,
                content TEXT NOT NULL,
                contextual_prefix TEXT NOT NULL,
                contextual_content TEXT NOT NULL,
                technical_codes_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_parent_id ON chunks(parent_id);
            """
        )
        conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def build(
        self,
        parents: list[ParentChunk],
        chunks: list[Chunk],
        embeddings: np.ndarray,
        embedding_model: str,
        sparse_weights: list[dict[int, float]] | None = None,
        doc_sources: dict[str, str] | None = None,
    ) -> None:
        """Overwrite and persist parents, chunks, and normalized FAISS vectors."""
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(f"Chunk count ({len(chunks)}) != embedding count ({embeddings.shape[0]})")

        self.close()
        if self.db_path.exists():
            self.db_path.unlink()

        conn = self._connect()
        conn.executemany(
            """
            INSERT OR REPLACE INTO parents
            (parent_id, doc_id, doc_title, page_start, page_end, heading, content, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    p.parent_id,
                    p.doc_id,
                    p.doc_title,
                    p.page_start,
                    p.page_end,
                    p.heading,
                    p.content,
                    json.dumps(p.metadata, ensure_ascii=False),
                )
                for p in parents
            ],
        )

        conn.executemany(
            """
            INSERT INTO chunks
            (chunk_id, parent_id, doc_id, doc_title, chunk_index, page_number, heading,
             content_type, content, contextual_prefix, contextual_content,
             technical_codes_json, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    c.chunk_id,
                    c.parent_id,
                    c.doc_id,
                    c.doc_title,
                    c.chunk_index,
                    c.page_number,
                    c.heading,
                    c.content_type,
                    c.content,
                    c.contextual_prefix,
                    c.contextual_content,
                    json.dumps(c.technical_codes, ensure_ascii=False),
                    json.dumps(c.metadata, ensure_ascii=False),
                )
                for c in chunks
            ],
        )
        conn.commit()

        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
        dim = int(vecs.shape[1]) if vecs.size else 1
        index = faiss.IndexFlatIP(dim)
        if vecs.shape[0] > 0:
            index.add(vecs)
        faiss.write_index(index, str(self.faiss_path))

        self._faiss_index = index
        self._chunk_ids = [c.chunk_id for c in chunks]
        self._sparse_inverted = {}
        if sparse_weights and len(sparse_weights) == len(chunks):
            inv: dict[int, list[tuple[int, float]]] = {}
            for doc_idx, sp in enumerate(sparse_weights):
                for tid, w in sp.items():
                    inv.setdefault(int(tid), []).append((doc_idx, float(w)))
            self._sparse_inverted = inv
            self.sparse_path.write_text(
                json.dumps({str(k): v for k, v in inv.items()}, separators=(",", ":")),
                encoding="utf-8",
            )
        elif self.sparse_path.exists():
            self.sparse_path.unlink()

        self._doc_sources = dict(doc_sources or {})
        self.manifest_path.write_text(
            json.dumps(
                {
                    "chunk_count": len(chunks),
                    "parent_count": len(parents),
                    "embedding_dim": dim,
                    "embedding_model": embedding_model,
                    "has_learned_sparse": bool(self._sparse_inverted),
                    "doc_sources": self._doc_sources,
                    "chunk_ids": self._chunk_ids,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def load(self) -> dict:
        """Load persisted FAISS index, optional learned-sparse index, and SQLite metadata."""
        if not self.faiss_path.exists() or not self.manifest_path.exists():
            raise FileNotFoundError(f"Index not found at {self.index_dir}. Run `indrag ingest` first.")
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._faiss_index = faiss.read_index(str(self.faiss_path))
        self._chunk_ids = list(manifest["chunk_ids"])
        self._doc_sources = dict(manifest.get("doc_sources") or {})
        self._sparse_inverted = {}
        if self.sparse_path.exists():
            raw_inv = json.loads(self.sparse_path.read_text(encoding="utf-8"))
            self._sparse_inverted = {
                int(k): [(int(i), float(w)) for i, w in v] for k, v in raw_inv.items()
            }
        self._connect()
        return manifest

    def get_doc_source_path(self, doc_id: str) -> Path | None:
        raw = self._doc_sources.get(doc_id)
        if raw:
            p = Path(raw)
            if p.is_file():
                return p
        return None

    @property
    def is_loaded(self) -> bool:
        return self._faiss_index is not None and len(self._chunk_ids) > 0

    @property
    def has_learned_sparse(self) -> bool:
        return bool(self._sparse_inverted)

    def search_learned_sparse(
        self, query_sparse: dict[int, float], top_k: int = 30
    ) -> list[tuple[str, float]]:
        """Dot-product search over persisted BGE-M3 learned sparse lexical weights."""
        if not query_sparse or not self._sparse_inverted:
            return []
        scores: dict[int, float] = {}
        for tid, qw in query_sparse.items():
            for doc_idx, dw in self._sparse_inverted.get(int(tid), ()):
                scores[doc_idx] = scores.get(doc_idx, 0.0) + qw * dw
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self._chunk_ids[i], float(sc)) for i, sc in ranked if 0 <= i < len(self._chunk_ids)]

    def search_dense(self, query_vec: np.ndarray, top_k: int = 30) -> list[tuple[str, float]]:
        """Return [(chunk_id, cosine_score)] sorted descending."""
        if self._faiss_index is None:
            self.load()
        assert self._faiss_index is not None
        if not self._chunk_ids:
            return []

        q = np.ascontiguousarray(query_vec, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        k = min(top_k, len(self._chunk_ids))
        scores, indices = self._faiss_index.search(q, k)

        results: list[tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if 0 <= idx < len(self._chunk_ids):
                results.append((self._chunk_ids[int(idx)], float(score)))
        return results

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        conn = self._connect()
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = conn.execute(
            f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
            chunk_ids,
        ).fetchall()
        out: dict[str, Chunk] = {}
        for r in rows:
            out[r["chunk_id"]] = Chunk(
                chunk_id=r["chunk_id"],
                parent_id=r["parent_id"],
                doc_id=r["doc_id"],
                doc_title=r["doc_title"],
                chunk_index=r["chunk_index"],
                page_number=r["page_number"],
                heading=r["heading"],
                content_type=r["content_type"],
                content=r["content"],
                contextual_prefix=r["contextual_prefix"],
                contextual_content=r["contextual_content"],
                technical_codes=json.loads(r["technical_codes_json"]),
                metadata=json.loads(r["metadata_json"]),
            )
        return out

    def get_parents_by_ids(self, parent_ids: list[str]) -> dict[str, ParentChunk]:
        if not parent_ids:
            return {}
        conn = self._connect()
        placeholders = ",".join("?" for _ in parent_ids)
        rows = conn.execute(
            f"SELECT * FROM parents WHERE parent_id IN ({placeholders})",
            parent_ids,
        ).fetchall()
        out: dict[str, ParentChunk] = {}
        for r in rows:
            out[r["parent_id"]] = ParentChunk(
                parent_id=r["parent_id"],
                doc_id=r["doc_id"],
                doc_title=r["doc_title"],
                page_start=r["page_start"],
                page_end=r["page_end"],
                heading=r["heading"],
                content=r["content"],
                metadata=json.loads(r["metadata_json"]),
            )
        return out

    def get_all_chunks(self) -> list[Chunk]:
        conn = self._connect()
        rows = conn.execute("SELECT * FROM chunks ORDER BY seq_id ASC").fetchall()
        return [
            Chunk(
                chunk_id=r["chunk_id"],
                parent_id=r["parent_id"],
                doc_id=r["doc_id"],
                doc_title=r["doc_title"],
                chunk_index=r["chunk_index"],
                page_number=r["page_number"],
                heading=r["heading"],
                content_type=r["content_type"],
                content=r["content"],
                contextual_prefix=r["contextual_prefix"],
                contextual_content=r["contextual_content"],
                technical_codes=json.loads(r["technical_codes_json"]),
                metadata=json.loads(r["metadata_json"]),
            )
            for r in rows
        ]
