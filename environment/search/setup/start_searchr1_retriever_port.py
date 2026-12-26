#!/usr/bin/env python
"""Start Search-R1 retrieval_server.py on a configurable port."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-path", required=True)
    parser.add_argument("--index_path", required=True)
    parser.add_argument("--corpus_path", required=True)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--retriever_name", default="e5")
    parser.add_argument("--retriever_model", default="intfloat/e5-base-v2")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--faiss_gpu", action="store_true")
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location(
        "search_r1_retrieval_server", Path(args.server_path)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load retrieval server from {args.server_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    module.config = module.Config(
        retrieval_method=args.retriever_name,
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        retrieval_topk=args.topk,
        faiss_gpu=args.faiss_gpu,
        retrieval_model_path=args.retriever_model,
        retrieval_pooling_method="mean",
        retrieval_query_max_length=256,
        retrieval_use_fp16=True,
        retrieval_batch_size=512,
    )
    module.retriever = module.get_retriever(module.config)
    uvicorn.run(module.app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
