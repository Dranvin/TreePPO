"""Sentence encoders for semantic search-query merging.

Two encoders are supported:

* `E5Encoder` — intfloat/e5-base-v2 + 'query: ' prefix + mean pool + L2 norm.
  Output: float32, unit-norm, 768-dim. Matches the retriever's encoder so
  semantic-equivalent merges align with retrieval-equivalent docs.

* `Qwen3Encoder` — Qwen/Qwen3-Embedding-0.6B (or 4B/8B) + last-token pool +
  L2 norm. Output: float32, unit-norm, 1024-dim (0.6B). Stronger semantic
  representation, ~5x slower on CPU than E5-base-v2.

`MockEncoder` lets unit tests run without GPU / model download by producing
deterministic unit vectors from a hash of the query text.

`build_encoder(model_path, ...)` routes to the right class based on the path.
"""

from __future__ import annotations

import hashlib
from typing import List, Optional, Protocol

import numpy as np


class EncoderLike(Protocol):
    embed_dim: int

    def encode(self, queries: List[str]) -> np.ndarray: ...


class E5Encoder:
    def __init__(
        self,
        model_path: str = "intfloat/e5-base-v2",
        device: str = "cuda",
        max_length: int = 64,
        batch_size: int = 64,
        use_fp16: bool = True,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.use_fp16 = use_fp16
        self._model = None
        self._tokenizer = None
        self.embed_dim = 768

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer
        import torch
        import warnings

        # If the configured cuda device isn't available in this process (common
        # when called from the verl driver under gpu_colocated turn_critic, since
        # all GPUs are claimed by Ray workers), fall back to CPU with a warning
        # rather than crashing the entire PPO step.
        if self.device != "cpu" and not torch.cuda.is_available():
            warnings.warn(
                f"E5Encoder: CUDA not visible in this process; falling back from "
                f"{self.device!r} to 'cpu'. For higher throughput, move embedding "
                f"into a Ray worker that has CUDA, or use a dedicated encoder GPU.",
                RuntimeWarning,
            )
            self.device = "cpu"
            self.use_fp16 = False

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, use_fast=True)
        model = AutoModel.from_pretrained(self.model_path)
        model.eval()
        if self.device != "cpu":
            model = model.to(self.device)
        if self.use_fp16 and self.device != "cpu":
            model = model.half()
        self._model = model
        self.embed_dim = int(model.config.hidden_size)
        self._torch = torch

    def encode(self, queries: List[str]) -> np.ndarray:
        if not queries:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        self._ensure_loaded()
        torch = self._torch
        out = np.empty((len(queries), self.embed_dim), dtype=np.float32)
        prefixed = [f"query: {q}" for q in queries]
        for start in range(0, len(queries), self.batch_size):
            chunk = prefixed[start : start + self.batch_size]
            batch = self._tokenizer(
                chunk,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                output = self._model(**batch, return_dict=True)
                hidden = output.last_hidden_state
                mask = batch["attention_mask"][..., None].bool()
                pooled = (
                    hidden.masked_fill(~mask, 0.0).sum(dim=1)
                    / batch["attention_mask"].sum(dim=1)[..., None]
                )
                pooled = torch.nn.functional.normalize(pooled, dim=-1)
            out[start : start + len(chunk)] = pooled.detach().cpu().float().numpy()
        return out


class Qwen3Encoder:
    """Qwen3-Embedding encoder (last-token pool + L2 norm).

    Default: Qwen/Qwen3-Embedding-0.6B (1024-dim). Loads as AutoModel
    (causal-LM backbone without LM head). Standard recipe per the model card.
    """

    def __init__(
        self,
        model_path: str = "Qwen/Qwen3-Embedding-0.6B",
        device: str = "cuda",
        max_length: int = 64,
        batch_size: int = 32,
        use_fp16: bool = True,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.use_fp16 = use_fp16
        self._model = None
        self._tokenizer = None
        self.embed_dim = 1024

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer
        import torch
        import warnings

        if self.device != "cpu" and not torch.cuda.is_available():
            warnings.warn(
                f"Qwen3Encoder: CUDA not visible in this process; falling back from "
                f"{self.device!r} to 'cpu'. Qwen3-Embedding-0.6B on CPU is ~5x slower "
                f"than E5-base-v2; consider moving embedding into a Ray worker.",
                RuntimeWarning,
            )
            self.device = "cpu"
            self.use_fp16 = False

        # Tokenizer: pad on the LEFT so the last token (after padding) is the
        # actual final content token, matching the official Qwen3-Embedding
        # recipe for last-token pool.
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, use_fast=True, padding_side="left"
        )
        model = AutoModel.from_pretrained(self.model_path)
        model.eval()
        if self.device != "cpu":
            model = model.to(self.device)
        if self.use_fp16 and self.device != "cpu":
            model = model.half()
        self._model = model
        self.embed_dim = int(model.config.hidden_size)
        self._torch = torch

    @staticmethod
    def _last_token_pool(last_hidden_states, attention_mask):
        # With padding_side='left' and AutoTokenizer's default add_special_tokens=True,
        # position -1 is the final emitted special token (Qwen3's <|endoftext|> here,
        # acting as the sentinel for last-token pool). This matches the official
        # Qwen3-Embedding recipe.
        return last_hidden_states[:, -1]

    def encode(self, queries: List[str]) -> np.ndarray:
        if not queries:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        self._ensure_loaded()
        torch = self._torch
        out = np.empty((len(queries), self.embed_dim), dtype=np.float32)
        for start in range(0, len(queries), self.batch_size):
            chunk = queries[start : start + self.batch_size]
            batch = self._tokenizer(
                chunk,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
                add_special_tokens=True,
            )
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                output = self._model(**batch, return_dict=True)
                pooled = self._last_token_pool(
                    output.last_hidden_state, batch["attention_mask"]
                )
                pooled = torch.nn.functional.normalize(pooled, dim=-1)
            out[start : start + len(chunk)] = pooled.detach().cpu().float().numpy()
        return out


class HttpE5Encoder:
    """HTTP client that delegates encoding to the retrieval service's /embed
    endpoint. Lets the MCTS pipeline reuse the retriever's already-GPU-resident
    e5 model (same weights, same `query: ` prefix, same mean-pool + L2 norm).
    """

    def __init__(
        self,
        url: str,
        embed_dim: int = 768,
        timeout: float = 60.0,
        chunk_size: int = 256,
        **_: object,
    ) -> None:
        self.url = url
        self.embed_dim = embed_dim
        self.timeout = timeout
        self.chunk_size = chunk_size

    def encode(self, queries: List[str]) -> np.ndarray:
        if not queries:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        import requests
        import time

        out = np.empty((len(queries), self.embed_dim), dtype=np.float32)
        for start in range(0, len(queries), self.chunk_size):
            chunk = queries[start : start + self.chunk_size]
            # Retry with backoff: /embed shares the retrieval service (port 8002),
            # so under concurrent load a transient empty body / 5xx / dropped
            # connection must not kill the run. Mirrors generation._batch_search.
            last_err = None
            vecs = None
            for attempt in range(6):
                try:
                    resp = requests.post(
                        self.url,
                        json={"queries": chunk, "is_query": True},
                        timeout=self.timeout,
                    )
                    resp.raise_for_status()
                    vecs = np.asarray(resp.json()["embeddings"], dtype=np.float32)
                    break
                except (
                    requests.exceptions.RequestException,
                    ValueError,
                    KeyError,
                ) as e:
                    last_err = e
                    wait = 2.0 * (2**attempt)
                    print(
                        f"[HttpE5Encoder] /embed call failed (attempt {attempt + 1}/6): "
                        f"{type(e).__name__}: {e}; retrying in {wait:.1f}s",
                        flush=True,
                    )
                    time.sleep(wait)
            if vecs is None:
                raise RuntimeError(
                    f"/embed at {self.url} failed after 6 attempts: {last_err}"
                )
            if vecs.shape[0] != len(chunk):
                raise RuntimeError(
                    f"HttpE5Encoder: expected {len(chunk)} vectors, got {vecs.shape[0]}"
                )
            if vecs.shape[1] != self.embed_dim:
                # First call: align to whatever the server returns.
                self.embed_dim = int(vecs.shape[1])
                # Reallocate output buffer with the corrected dim.
                new_out = np.empty((len(queries), self.embed_dim), dtype=np.float32)
                new_out[:start] = (
                    out[:start, : self.embed_dim]
                    if out.shape[1] >= self.embed_dim
                    else 0.0
                )
                out = new_out
            out[start : start + len(chunk)] = vecs
        return out


def build_encoder(model_path: str, **kwargs) -> "EncoderLike":
    """Pick encoder class by model path. Override with explicit kwarg `cls`.

    If `http_url` is provided (or `MCTS_ENCODER_URL` env var is set), build an
    HttpE5Encoder that delegates to the retrieval service instead of loading a
    local copy. This lets the driver process — which has no Ray GPU resource —
    still benefit from GPU embedding.
    """
    import os

    cls = kwargs.pop("cls", None)
    http_url = kwargs.pop("http_url", None) or os.environ.get("MCTS_ENCODER_URL")
    if http_url:
        # Strip kwargs the HTTP encoder doesn't accept.
        for k in ("device", "max_length", "batch_size", "use_fp16"):
            kwargs.pop(k, None)
        return HttpE5Encoder(url=http_url, **kwargs)
    if cls is None:
        lower = model_path.lower()
        if "qwen3-embedding" in lower or "qwen3_embedding" in lower:
            cls = Qwen3Encoder
        else:
            cls = E5Encoder
    return cls(model_path=model_path, **kwargs)


class MockEncoder:
    """Deterministic hash-based unit-vector encoder for tests."""

    def __init__(self, embed_dim: int = 32, seed_salt: str = "mcts-branching"):
        self.embed_dim = embed_dim
        self._seed_salt = seed_salt

    def _vec_for(self, query: str) -> np.ndarray:
        digest = hashlib.sha256(
            (self._seed_salt + "|" + query).encode("utf-8")
        ).digest()
        # Expand digest into embed_dim floats deterministically.
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        v = rng.standard_normal(self.embed_dim).astype(np.float32)
        norm = float(np.linalg.norm(v))
        return v / (norm if norm > 0 else 1.0)

    def encode(self, queries: List[str]) -> np.ndarray:
        if not queries:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        return np.stack([self._vec_for(q) for q in queries], axis=0)
