"""Build the main HotpotQA training mixture from FlashRAG JSONL."""

import argparse
import collections
import json
import random
from pathlib import Path

import pandas as pd

# reuse the exact prompt + row builder so the parquet is byte-compatible with training data
from prepare_train_data import make_row  # noqa: E402  (same dir; prompt layout lives there)

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw" / "FlashRAG_datasets" / "hotpotqa" / "train.jsonl"
LEVELS = ("easy", "medium", "hard")


def load_by_level(raw):
    """Group FlashRAG rows by metadata.level -> {level: [ex, ...]}."""
    buckets = collections.defaultdict(list)
    with open(raw) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            md = ex.get("metadata") or {}
            buckets[md.get("level")].append(ex)
    return buckets


def build_rows(exs, start_idx):
    """FlashRAG ex -> Search-R1 row, carrying level/type into extra_info & metadata."""
    rows = []
    for j, ex in enumerate(exs):
        md = ex.get("metadata") or {}
        answers = list(
            ex.get("golden_answers") or ([ex["answer"]] if ex.get("answer") else [])
        )
        row = make_row(
            start_idx + j,
            ex.get("id", start_idx + j),
            ex["question"],
            answers,
            "hotpotqa",
        )
        row["extra_info"] = {
            **row["extra_info"],
            "level": md.get("level"),
            "type": md.get("type"),
        }
        row["metadata"] = {
            **row["metadata"],
            "level": md.get("level"),
            "type": md.get("type"),
        }
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n", type=int, default=20000, help="total rows")
    ap.add_argument("--validation", help="Separate held-out HotpotQA JSONL")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    args.ratio = "2:6:2"
    weights = [2, 6, 2]
    raw = Path(args.raw)
    if not raw.exists():
        raise FileNotFoundError(
            f"raw not found: {raw}\nProvide a local FlashRAG HotpotQA JSONL via --raw."
        )

    buckets = load_by_level(raw)
    print("available per level:", {lv: len(buckets.get(lv, [])) for lv in LEVELS})

    # split n by the given weights; remainder -> medium
    sw = sum(weights)
    per = {lv: int(args.n * w / sw) for lv, w in zip(LEVELS, weights)}
    per["medium"] += args.n - sum(per.values())
    print(f"target mix ({args.ratio}):", per)

    rng = random.Random(args.seed)
    picked = []
    for lv in LEVELS:
        pool = buckets.get(lv, [])
        want = per[lv]
        if want > len(pool):
            raise ValueError(
                f"level '{lv}' has only {len(pool)} < requested {want}; lower --n"
            )
        picked.append(rng.sample(pool, want))
        print(f"  sampled {want}/{len(pool)} from level={lv}")

    # build rows, then shuffle so levels are interleaved (avoid level-blocked batches)
    rows = []
    idx = 0
    for chunk in picked:
        rows.extend(build_rows(chunk, idx))
        idx += len(chunk)
    rng.shuffle(rows)
    # re-stamp extra_info.index to the final shuffled position (kept unique & contiguous)
    for i, r in enumerate(rows):
        r["extra_info"] = {**r["extra_info"], "index": i}

    df = pd.DataFrame(rows)

    out = Path(args.out) if args.out else REPO / "data/search/train.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.validation:
        with open(args.validation) as f:
            val_rows = build_rows([json.loads(line) for line in f if line.strip()], 0)
        train_questions = {r["question"].strip() for r in rows}
        if not val_rows or any(
            r["question"].strip() in train_questions for r in val_rows
        ):
            raise ValueError("Expected a nonempty disjoint validation split")
        for r in val_rows:
            r["extra_info"]["split"] = "val"
        val_path = out.with_name("val.parquet")
        if val_path == out:
            raise ValueError("Choose a different training output name")
        pd.DataFrame(val_rows).to_parquet(val_path, index=False)
    df.to_parquet(out, index=False)

    lv_final = collections.Counter(r["metadata"]["level"] for r in rows)
    typ_final = collections.Counter(r["metadata"]["type"] for r in rows)
    print(f"\nwrote {len(df)} rows -> {out}")
    print("final level dist:", dict(lv_final))
    print("final type dist :", dict(typ_final))


if __name__ == "__main__":
    main()
