"""
CS336 Assignment 1 — BPE Tokenizer (encode / decode)

Implements the Tokenizer class as specified in the assignment.
Works with vocab/merges files produced by train_bpe.py (pickle format).
"""

from __future__ import annotations

import pickle
import regex as re
from typing import Iterable, Iterator

# GPT-2 / tiktoken style pre-tokenization pattern
PAT = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


class Tokenizer:
    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        """
        Parameters
        ----------
        vocab          : dict[int, bytes]         — token ID → token bytes
        merges         : list[tuple[bytes, bytes]] — ordered list of BPE merges
        special_tokens : list[str] | None          — strings that are always a
                         single token; appended to vocab if not already there
        """
        self.vocab: dict[int, bytes] = dict(vocab)
        self.merges: list[tuple[bytes, bytes]] = list(merges)
        self.special_tokens: list[str] = list(special_tokens) if special_tokens else []

        # bytes → ID reverse mapping
        self._bytes_to_id: dict[bytes, int] = {b: i for i, b in self.vocab.items()}

        # Append any special tokens not yet in vocab
        for tok in self.special_tokens:
            tok_bytes = tok.encode("utf-8")
            if tok_bytes not in self._bytes_to_id:
                new_id = max(self.vocab) + 1 if self.vocab else 0
                self.vocab[new_id] = tok_bytes
                self._bytes_to_id[tok_bytes] = new_id

        # merge pair → rank (index in merges list; lower = higher priority)
        self._merge_rank: dict[tuple[bytes, bytes], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }

        # Pre-compile a regex that splits text on special tokens.
        # Sorted longest-first so overlapping tokens are matched correctly.
        if self.special_tokens:
            sorted_specials = sorted(self.special_tokens, key=len, reverse=True)
            escaped = [re.escape(s) for s in sorted_specials]
            # Capturing group keeps the delimiter in re.split output
            self._special_pat = re.compile("(" + "|".join(escaped) + ")")
        else:
            self._special_pat = None

    # ------------------------------------------------------------------
    # Class method: construct from serialised files
    # ------------------------------------------------------------------

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        """
        Load vocab and merges from files produced by train_bpe.py.

        Supports pickle (.pkl) files (the format used by train_bpe.py).
        Falls back to a simple text format if the file is not a pickle:
          - vocab file: one "ID\\tHEX_BYTES" line per token
          - merges file: one "HEX_A HEX_B" line per merge
        """
        # ── vocab ──────────────────────────────────────────────────────
        try:
            with open(vocab_filepath, "rb") as f:
                vocab: dict[int, bytes] = pickle.load(f)
        except (pickle.UnpicklingError, Exception):
            vocab = {}
            with open(vocab_filepath, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\n")
                    if not line or line.startswith("#"):
                        continue
                    id_str, hex_str = line.split("\t", 1)
                    vocab[int(id_str)] = bytes.fromhex(hex_str)

        # ── merges ─────────────────────────────────────────────────────
        try:
            with open(merges_filepath, "rb") as f:
                merges: list[tuple[bytes, bytes]] = pickle.load(f)
        except (pickle.UnpicklingError, Exception):
            merges = []
            with open(merges_filepath, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\n")
                    if not line or line.startswith("#"):
                        continue
                    h1, h2 = line.split(" ", 1)
                    merges.append((bytes.fromhex(h1), bytes.fromhex(h2)))

        return cls(vocab, merges, special_tokens)

    # ------------------------------------------------------------------
    # encode
    # ------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Encode a string into a list of token IDs."""
        ids: list[int] = []

        # Split on special tokens first; the capturing group keeps them.
        if self._special_pat:
            segments = self._special_pat.split(text)
        else:
            segments = [text]

        for segment in segments:
            if not segment:
                continue
            seg_bytes = segment.encode("utf-8")
            # Is this segment a special token?
            if seg_bytes in self._bytes_to_id and segment in self.special_tokens:
                ids.append(self._bytes_to_id[seg_bytes])
            else:
                # Regular text: pre-tokenise then apply BPE merges
                for match in PAT.finditer(segment):
                    word = match.group(0)
                    ids.extend(self._encode_pretoken(word.encode("utf-8")))

        return ids

    def _encode_pretoken(self, token_bytes: bytes) -> list[int]:
        """Apply BPE merges to a single pre-token (bytes) and return token IDs."""
        # Start with individual bytes
        pieces: list[bytes] = [bytes([b]) for b in token_bytes]

        if len(pieces) <= 1:
            return [self._bytes_to_id[p] for p in pieces]

        # Greedily apply the highest-priority (lowest-rank) applicable merge
        # until no more merges apply.
        while True:
            best_rank = len(self.merges)  # sentinel: no valid merge found
            best_idx = -1

            for i in range(len(pieces) - 1):
                pair = (pieces[i], pieces[i + 1])
                rank = self._merge_rank.get(pair, len(self.merges))
                if rank < best_rank:
                    best_rank = rank
                    best_idx = i

            if best_idx == -1:
                break  # no applicable merge

            # Merge pieces[best_idx] and pieces[best_idx + 1]
            merged = pieces[best_idx] + pieces[best_idx + 1]
            pieces = pieces[:best_idx] + [merged] + pieces[best_idx + 2:]

        return [self._bytes_to_id[p] for p in pieces]

    # ------------------------------------------------------------------
    # encode_iterable  (lazy / memory-efficient)
    # ------------------------------------------------------------------

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        Lazily encode an iterable of strings (e.g., an open file handle).

        Each string from the iterable is encoded independently and token IDs
        are yielded one by one — the full file is never loaded into memory.

        Note: because each string is encoded independently, chunk boundaries
        must not fall in the middle of a special token for results to match
        a full-file encode.  When the iterable is a file opened line-by-line
        this is safe (newlines cannot be part of most special tokens).
        """
        for chunk in iterable:
            for token_id in self.encode(chunk):
                yield token_id

    # ------------------------------------------------------------------
    # decode
    # ------------------------------------------------------------------

    def decode(self, ids: list[int]) -> str:
        """
        Decode a list of token IDs back to a string.

        Malformed byte sequences are replaced with the Unicode replacement
        character U+FFFD (via errors='replace').
        """
        raw_bytes = b"".join(self.vocab[i] for i in ids)
        return raw_bytes.decode("utf-8", errors="replace")


# ------------------------------------------------------------------
# Serialisation helpers (matching train_bpe.py output format)
# ------------------------------------------------------------------

def save_vocab(vocab: dict[int, bytes], path: str) -> None:
    """Save vocab as a pickle file."""
    with open(path, "wb") as f:
        pickle.dump(vocab, f)


def save_merges(merges: list[tuple[bytes, bytes]], path: str) -> None:
    """Save merges as a pickle file."""
    with open(path, "wb") as f:
        pickle.dump(merges, f)


def load_vocab(path: str) -> dict[int, bytes]:
    with open(path, "rb") as f:
        return pickle.load(f)


def load_merges(path: str) -> list[tuple[bytes, bytes]]:
    with open(path, "rb") as f:
        return pickle.load(f)


# ------------------------------------------------------------------
# Quick self-test (run with: python tokenizer.py)
# ------------------------------------------------------------------

if __name__ == "__main__":
    print("Running self-tests …\n")

    # --- Minimal example from the assignment PDF ---
    vocab_ex: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    extra = {
        256: b"th",
        257: b" c",
        258: b" a",
        259: b"the",
        260: b" at",
    }
    vocab_ex.update(extra)
    merges_ex: list[tuple[bytes, bytes]] = [
        (b"t", b"h"),
        (b" ", b"c"),
        (b" ", b"a"),
        (b"th", b"e"),
        (b" a", b"t"),
    ]

    tok = Tokenizer(vocab_ex, merges_ex)
    result = tok.encode("the cat ate")
    print("encode('the cat ate'):", result)
    # With a 256-byte base vocab, IDs for ASCII bytes equal their byte value.
    # Merge tokens start at 256.  The assignment PDF's example uses a tiny
    # 11-token vocab (IDs 0-10), so absolute IDs differ; we validate the
    # *bytes* decoded back from the IDs instead.
    decoded_segs = [tok.vocab[i] for i in result]
    expected_segs = [b"the", b" c", b"a", b"t", b" at", b"e"]
    assert decoded_segs == expected_segs, \
        f"Expected byte segments {expected_segs}, got {decoded_segs}"
    print("✓ byte segments match assignment example\n")

    # --- Round-trip ---
    for text in [
        "Hello, world!",
        "the cat ate",
        "UTF-8 multi-byte: こんにちは",
        "emoji: 🌍",
    ]:
        encoded = tok.encode(text)
        decoded = tok.decode(encoded)
        assert decoded == text, f"Round-trip failed for {text!r}: got {decoded!r}"
    print("✓ round-trip correct for all test strings\n")

    # --- Special tokens ---
    vocab_sp = dict(vocab_ex)
    vocab_sp[261] = b"<|endoftext|>"
    tok_sp = Tokenizer(vocab_sp, merges_ex, special_tokens=["<|endoftext|>"])
    r = tok_sp.encode("the<|endoftext|>the")
    assert 261 in r, "special token not recognised"
    print("encode with special token:", r)
    print("✓ special token handled correctly\n")

    # --- Auto-append special token not in vocab ---
    tok_auto = Tokenizer(vocab_ex, merges_ex, special_tokens=["<|new|>"])
    r2 = tok_auto.encode("the<|new|>the")
    new_id = tok_auto._bytes_to_id[b"<|new|>"]
    assert new_id in r2
    print("auto-appended special token id:", new_id)
    print("encode result:", r2)
    print("✓ auto-append special token correct\n")

    # --- encode_iterable ---
    lines = ["the cat", " ate"]
    ids_iter = list(tok.encode_iterable(lines))
    ids_direct = tok.encode("the cat") + tok.encode(" ate")
    assert ids_iter == ids_direct
    print("encode_iterable:", ids_iter)
    print("✓ encode_iterable matches direct encode\n")

    # --- Malformed bytes in decode ---
    bad = tok.decode([0xFF, 0xFE])   # IDs 255 and 254 (individual bytes; may be invalid UTF-8)
    print("decode of potentially-invalid bytes (errors=replace):", repr(bad))
    print("✓ decode with errors='replace' does not crash\n")

    print("All tests passed ✅")