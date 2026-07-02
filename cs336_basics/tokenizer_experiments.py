"""
CS336 Assignment 1 - Problem (tokenizer_experiments), parts (a)-(d).

This problem has no autograder test; it produces the numbers you report.
Run from the repo root, e.g.:  uv run python tokenizer_experiments.py

Adjust the CONFIG block to match your paths and serialized tokenizer filenames.
"""

import time
import random
from pathlib import Path

import numpy as np

# Tokenizer class import. If your `class Tokenizer` is in a different file
# (e.g. cs336_basics/bpe.py or train_bpe.py), change this line to match.
from cs336_basics.tokenizer import Tokenizer

# ----------------------------------------------------------------------
# CONFIG -- edit these
# ----------------------------------------------------------------------
# Repo root = the folder that CONTAINS the cs336_basics package.
# On WSL this would be: Path("/mnt/d/python/assignment1-basics")
REPO = Path(r"D:\python\assignment1-basics")

# Trained tokenizers (pickle). VERIFY the vocab filenames exist -- you only confirmed merges.
TOK_DIR = REPO / "cs336_basics" / "output"
TS_VOCAB = TOK_DIR / "ts_vocab.pkl"
TS_MERGES = TOK_DIR / "ts_merges.pkl"
OWT_VOCAB = TOK_DIR / "owt_vocab.pkl"
OWT_MERGES = TOK_DIR / "owt_merges.pkl"

# Datasets -- fix DATA_DIR if your .txt files live elsewhere.
DATA_DIR = REPO / "data"
TS_TRAIN = DATA_DIR / "TinyStoriesV2-GPT4-train.txt"
TS_VALID = DATA_DIR / "TinyStoriesV2-GPT4-valid.txt"
OWT_TRAIN = DATA_DIR / "owt_train.txt"
OWT_VALID = DATA_DIR / "owt_valid.txt"

SPECIAL = ["<|endoftext|>"]
SEED = 42

# Part (d) re-encodes the FULL train + valid sets -> slow. Off by default.
RUN_PART_D = False
OUT_DIR = REPO / "cs336_basics" / "output" / "tokenized"  # uint16 .npy files go here

# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def load_tokenizers():
    ts = Tokenizer.from_files(TS_VOCAB, TS_MERGES, special_tokens=SPECIAL)
    owt = Tokenizer.from_files(OWT_VOCAB, OWT_MERGES, special_tokens=SPECIAL)
    return ts, owt


def sample_documents(path, n=10, seed=SEED):
    """Documents are delimited by <|endoftext|>; sample n of them."""
    text = Path(path).read_text(encoding="utf-8")
    docs = [d for d in text.split("<|endoftext|>") if d.strip()]
    rng = random.Random(seed)
    return rng.sample(docs, min(n, len(docs)))


def compression_ratio(tokenizer, docs):
    """bytes / token over the sampled documents."""
    total_bytes = sum(len(d.encode("utf-8")) for d in docs)
    total_tokens = sum(len(tokenizer.encode(d)) for d in docs)
    return total_bytes / total_tokens, total_bytes, total_tokens


def estimate_throughput(tokenizer, path, max_bytes=10_000_000):
    """Encode a chunk, return bytes/second."""
    with open(path, encoding="utf-8") as f:
        text = f.read(max_bytes)
    n_bytes = len(text.encode("utf-8"))
    start = time.perf_counter()
    tokenizer.encode(text)
    elapsed = time.perf_counter() - start
    return n_bytes / elapsed


def encode_dataset_to_npy(tokenizer, input_path, output_path, batch=1_000_000):
    """Stream-encode a large file to a uint16 .npy without holding billions of Python ints."""
    chunks, buf = [], []
    with open(input_path, encoding="utf-8") as f:
        for tid in tokenizer.encode_iterable(f):
            buf.append(tid)
            if len(buf) >= batch:
                chunks.append(np.array(buf, dtype=np.uint16))
                buf = []
    if buf:
        chunks.append(np.array(buf, dtype=np.uint16))
    arr = np.concatenate(chunks) if chunks else np.array([], dtype=np.uint16)
    np.save(output_path, arr)
    print(f"  {input_path}  ->  {output_path}  ({arr.size:,} tokens)")
    return arr


# ----------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------
def main():
    ts_tok, owt_tok = load_tokenizers()
    ts_docs = sample_documents(TS_VALID, 10)
    owt_docs = sample_documents(OWT_VALID, 10)

    print("\n=== (a) compression ratio (bytes/token), matched tokenizers ===")
    r, b, t = compression_ratio(ts_tok, ts_docs)
    print(f"  TinyStories tok on TinyStories: {r:.3f}  ({b:,} bytes / {t:,} tokens)")
    r, b, t = compression_ratio(owt_tok, owt_docs)
    print(f"  OWT tok on OWT:                 {r:.3f}  ({b:,} bytes / {t:,} tokens)")

    print("\n=== (b) TinyStories tokenizer on OWT sample (mismatched) ===")
    r, b, t = compression_ratio(ts_tok, owt_docs)
    print(f"  TinyStories tok on OWT:         {r:.3f}  ({b:,} bytes / {t:,} tokens)")

    print("\n=== (c) throughput + Pile (825 GB) estimate ===")
    bps = estimate_throughput(owt_tok, OWT_VALID)
    pile_bytes = 825 * 1024**3
    secs = pile_bytes / bps
    print(f"  throughput:     {bps/1e6:.2f} MB/s")
    print(f"  Pile estimate:  {secs:,.0f} s  =  {secs/3600:.1f} h  =  {secs/86400:.2f} days")

    if RUN_PART_D:
        print("\n=== (d) encode full train+valid -> uint16 .npy ===")
        OUT_DIR.mkdir(exist_ok=True)
        encode_dataset_to_npy(ts_tok, TS_TRAIN, OUT_DIR / "ts_train.npy")
        encode_dataset_to_npy(ts_tok, TS_VALID, OUT_DIR / "ts_valid.npy")
        encode_dataset_to_npy(owt_tok, OWT_TRAIN, OUT_DIR / "owt_train.npy")
        encode_dataset_to_npy(owt_tok, OWT_VALID, OUT_DIR / "owt_valid.npy")


if __name__ == "__main__":
    main()
