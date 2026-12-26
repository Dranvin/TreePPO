"""Bounded LRU cache + batched dispatch for search-query embeddings.

Sits between SemanticTree and the encoder. Caller passes raw query texts; cache
returns embeddings, encoding only the unseen ones in a single batch. Persisted
to disk as a single .npz so resume after trainer restart is one mmap-style read.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .e5_encoder import EncoderLike


def _normalize(query: str) -> str:
    return " ".join((query or "").strip().lower().split())


class EmbedCache:
    def __init__(
        self,
        encoder: EncoderLike,
        max_size: int = 200_000,
        persist_path: Optional[str] = None,
    ) -> None:
        self.encoder = encoder
        self.max_size = max_size
        self.persist_path = Path(persist_path) if persist_path else None
        self._cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._dirty = 0  # cache writes since last persist
        if self.persist_path is not None and self.persist_path.exists():
            self._load_from_disk(self.persist_path)

    @property
    def embed_dim(self) -> int:
        return int(self.encoder.embed_dim)

    def __len__(self) -> int:
        return len(self._cache)

    def encode(self, queries: List[str]) -> np.ndarray:
        """Return embeddings for `queries`, encoding cache misses in one batch.

        Output rows are aligned with input order. Normalization is applied
        internally; the same raw query encoded twice always returns the same
        cached vector (even if the caller's casing/spacing varies).
        """
        if not queries:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        norms = [_normalize(q) for q in queries]
        misses: List[int] = []
        seen_misses: Dict[str, int] = {}
        for i, n in enumerate(norms):
            if n in self._cache:
                self._cache.move_to_end(n)
                continue
            if n in seen_misses:
                continue
            seen_misses[n] = i
            misses.append(i)

        if misses:
            miss_queries = [norms[i] for i in misses]
            new_embs = self.encoder.encode(miss_queries)
            for nq, emb in zip(miss_queries, new_embs):
                self._cache[nq] = emb.astype(np.float32, copy=False)
                self._dirty += 1
            self._maybe_evict()

        out = np.empty((len(queries), self.embed_dim), dtype=np.float32)
        for i, n in enumerate(norms):
            out[i] = self._cache[n]
            self._cache.move_to_end(n)
        return out

    def _maybe_evict(self) -> None:
        while len(self._cache) > self.max_size:
            self._cache.popitem(last=False)

    # ---------------- persistence ----------------

    def flush(self, force: bool = False) -> None:
        if self.persist_path is None:
            return
        if not force and self._dirty == 0:
            return
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._cache:
            np.savez(
                self.persist_path,
                queries=np.asarray([], dtype=object),
                embeddings=np.zeros((0, self.embed_dim), dtype=np.float32),
            )
            self._dirty = 0
            return
        queries = list(self._cache.keys())
        matrix = np.stack([self._cache[q] for q in queries], axis=0)
        # Write through an explicit file handle so np.savez doesn't rewrite the
        # path (it auto-appends .npz when given a string without that suffix).
        tmp = self.persist_path.with_suffix(self.persist_path.suffix + ".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, queries=np.asarray(queries, dtype=object), embeddings=matrix)
        tmp.replace(self.persist_path)
        self._dirty = 0

    def _load_from_disk(self, path: Path) -> None:
        data = np.load(path, allow_pickle=True)
        queries = [str(q) for q in data["queries"].tolist()]
        matrix = data["embeddings"]
        if matrix.size and matrix.shape[1] != self.embed_dim:
            import warnings

            warnings.warn(
                f"EmbedCache at {path} has dim={matrix.shape[1]} but current "
                f"encoder.embed_dim={self.embed_dim}; discarding cache to avoid "
                f"matrix-multiply dim mismatch downstream.",
                RuntimeWarning,
            )
            return
        for q, vec in zip(queries, matrix):
            self._cache[q] = vec.astype(np.float32, copy=False)
        self._maybe_evict()
