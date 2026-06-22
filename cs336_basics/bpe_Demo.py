"""
Byte-Pair Encoding (BPE) Tokenizer
基于 Stanford CS336 Assignment 1 规范实现

用法:
    python bpe_tokenizer.py --input <文本文件> --vocab-size <词表大小> [选项]

示例:
    python bpe_tokenizer.py --input corpus.txt --vocab-size 1000
    python bpe_tokenizer.py --input corpus.txt --vocab-size 500 --special-tokens "<|endoftext|>"
    python bpe_tokenizer.py --input corpus.txt --vocab-size 1000 --encode "hello world"
"""

import argparse
import collections
import os
import re
import regex
import sys
from typing import Optional

# GPT-2 风格的预分词正则（来自 tiktoken）
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


# ──────────────────────────────────────────────
# 训练
# ──────────────────────────────────────────────

def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str] | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    训练 BPE tokenizer。

    参数:
        input_path:     训练语料文件路径
        vocab_size:     最终词表大小（含初始256字节 + 特殊 token + 合并 token）
        special_tokens: 特殊 token 列表，如 ["<|endoftext|>"]

    返回:
        vocab:   dict[int, bytes]  —— token ID → token 字节串
        merges:  list[tuple[bytes, bytes]]  —— 按创建顺序排列的合并操作
    """
    if special_tokens is None:
        special_tokens = []

    # ── 1. 词表初始化 ──────────────────────────────────────────────────────────
    # 前 256 个 ID 对应字节 0-255
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    # 追加特殊 token
    for tok in special_tokens:
        if tok.encode("utf-8") not in vocab.values():
            vocab[len(vocab)] = tok.encode("utf-8")

    # 合并操作最多能执行多少次
    num_merges = vocab_size - len(vocab)
    if num_merges <= 0:
        return vocab, []

    # ── 2. 读取语料 ────────────────────────────────────────────────────────────
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    # ── 3. 按特殊 token 切分，避免跨文档合并 ───────────────────────────────────
    if special_tokens:
        pattern = "|".join(re.escape(t) for t in special_tokens)
        chunks = re.split(pattern, text)
    else:
        chunks = [text]

    # ── 4. 预分词：用正则对每个 chunk 分词，统计 pre-token 频次 ────────────────
    # pretok_freq: tuple[bytes, ...] → int
    pretok_freq: dict[tuple[bytes, ...], int] = collections.defaultdict(int)
    for chunk in chunks:
        for m in regex.finditer(PAT, chunk):
            word = m.group()
            # 每个字符编为 UTF-8 字节序列，拆成单字节元组
            token_seq: tuple[bytes, ...] = tuple(bytes([b]) for b in word.encode("utf-8"))
            pretok_freq[token_seq] += 1

    # ── 5. 统计初始 pair 频次 ──────────────────────────────────────────────────
    pair_freq: dict[tuple[bytes, bytes], int] = collections.defaultdict(int)
    for seq, freq in pretok_freq.items():
        for i in range(len(seq) - 1):
            pair_freq[(seq[i], seq[i + 1])] += freq

    # ── 6. 迭代合并 ────────────────────────────────────────────────────────────
    merges: list[tuple[bytes, bytes]] = []

    for _ in range(num_merges):
        if not pair_freq:
            break

        # 取频次最高的 pair；同频时取字典序最大的
        best_pair = max(pair_freq, key=lambda p: (pair_freq[p], p))
        if pair_freq[best_pair] == 0:
            break

        left, right = best_pair
        merged = left + right
        merges.append((left, right))

        # 将 merged token 加入词表
        vocab[len(vocab)] = merged

        # ── 更新 pretok_freq 并增量更新 pair_freq ─────────────────────────────
        new_pretok_freq: dict[tuple[bytes, ...], int] = {}
        for seq, freq in pretok_freq.items():
            new_seq = _apply_merge(seq, left, right, merged)
            if new_seq is seq:          # 未发生合并，原样保留
                new_pretok_freq[seq] = freq
            else:
                # 减掉旧 pair 计数
                for i in range(len(seq) - 1):
                    pair_freq[(seq[i], seq[i + 1])] -= freq
                    if pair_freq[(seq[i], seq[i + 1])] == 0:
                        del pair_freq[(seq[i], seq[i + 1])]
                # 增加新 pair 计数
                new_pretok_freq[new_seq] = new_pretok_freq.get(new_seq, 0) + freq
                for i in range(len(new_seq) - 1):
                    pair_freq[(new_seq[i], new_seq[i + 1])] = (
                        pair_freq.get((new_seq[i], new_seq[i + 1]), 0) + freq
                    )
        pretok_freq = new_pretok_freq

    return vocab, merges


def _apply_merge(
    seq: tuple[bytes, ...],
    left: bytes,
    right: bytes,
    merged: bytes,
) -> tuple[bytes, ...]:
    """将 seq 中所有相邻 (left, right) 替换为 merged，若无替换则返回原对象。"""
    if len(seq) < 2:
        return seq
    changed = False
    result: list[bytes] = []
    i = 0
    while i < len(seq):
        if i < len(seq) - 1 and seq[i] == left and seq[i + 1] == right:
            result.append(merged)
            i += 2
            changed = True
        else:
            result.append(seq[i])
            i += 1
    return tuple(result) if changed else seq


# ──────────────────────────────────────────────
# 编码 / 解码
# ──────────────────────────────────────────────

class Tokenizer:
    """
    BPE Tokenizer —— 支持编码和解码。
    """

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []

        # 反向映射：bytes → id
        self._bytes_to_id: dict[bytes, int] = {v: k for k, v in vocab.items()}

        # 确保特殊 token 在词表中
        for tok in self.special_tokens:
            tok_bytes = tok.encode("utf-8")
            if tok_bytes not in self._bytes_to_id:
                new_id = max(self.vocab) + 1
                self.vocab[new_id] = tok_bytes
                self._bytes_to_id[tok_bytes] = new_id

        # 合并顺序索引（用于快速查找优先级）
        self._merge_rank: dict[tuple[bytes, bytes], int] = {
            pair: idx for idx, pair in enumerate(merges)
        }

    # ── 从文件加载 ─────────────────────────────────────────────────────────────
    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        vocab = _load_vocab(vocab_filepath)
        merges = _load_merges(merges_filepath)
        return cls(vocab, merges, special_tokens)

    # ── 编码 ───────────────────────────────────────────────────────────────────
    def encode(self, text: str) -> list[int]:
        ids: list[int] = []

        # 先按特殊 token 切分
        if self.special_tokens:
            pattern = "|".join(re.escape(t) for t in self.special_tokens)
            parts = re.split(f"({pattern})", text)
        else:
            parts = [text]

        for part in parts:
            if not part:
                continue
            if part in self.special_tokens:
                ids.append(self._bytes_to_id[part.encode("utf-8")])
            else:
                ids.extend(self._encode_chunk(part))
        return ids

    def _encode_chunk(self, text: str) -> list[int]:
        """对普通文本块（不含特殊 token）进行 BPE 编码。"""
        ids: list[int] = []
        for m in regex.finditer(PAT, text):
            word = m.group()
            token_seq: list[bytes] = [bytes([b]) for b in word.encode("utf-8")]
            token_seq = self._apply_merges(token_seq)
            ids.extend(self._bytes_to_id[t] for t in token_seq)
        return ids

    def _apply_merges(self, seq: list[bytes]) -> list[bytes]:
        """对 bytes 列表按 merges 顺序应用合并。"""
        while len(seq) > 1:
            # 找到排名最高（索引最小）的相邻 pair
            best_rank = len(self.merges)
            best_i = -1
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                rank = self._merge_rank.get(pair, len(self.merges))
                if rank < best_rank:
                    best_rank = rank
                    best_i = i
            if best_i == -1:
                break
            left, right = seq[best_i], seq[best_i + 1]
            seq = seq[:best_i] + [left + right] + seq[best_i + 2:]
        return seq

    def encode_iterable(self, iterable):
        """惰性编码可迭代字符串（如文件句柄），节省内存。"""
        for text in iterable:
            yield from self.encode(text)

    # ── 解码 ───────────────────────────────────────────────────────────────────
    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")


# ──────────────────────────────────────────────
# 序列化 / 反序列化
# ──────────────────────────────────────────────

def save_vocab(vocab: dict[int, bytes], path: str) -> None:
    """将词表保存到文件，每行格式：<id>\t<hex>"""
    with open(path, "w", encoding="utf-8") as f:
        for idx in sorted(vocab):
            f.write(f"{idx}\t{vocab[idx].hex()}\n")


def save_merges(merges: list[tuple[bytes, bytes]], path: str) -> None:
    """将 merges 保存到文件，每行格式：<hex1> <hex2>"""
    with open(path, "w", encoding="utf-8") as f:
        for left, right in merges:
            f.write(f"{left.hex()} {right.hex()}\n")


def _load_vocab(path: str) -> dict[int, bytes]:
    vocab: dict[int, bytes] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            idx_str, hex_str = line.split("\t", 1)
            vocab[int(idx_str)] = bytes.fromhex(hex_str)
    return vocab


def _load_merges(path: str) -> list[tuple[bytes, bytes]]:
    merges: list[tuple[bytes, bytes]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            h1, h2 = line.split(" ", 1)
            merges.append((bytes.fromhex(h1), bytes.fromhex(h2)))
    return merges


# ──────────────────────────────────────────────
# 统计辅助
# ──────────────────────────────────────────────

def _longest_token(vocab: dict[int, bytes]) -> tuple[int, bytes]:
    return max(vocab.items(), key=lambda kv: len(kv[1]))


def _show_vocab_sample(vocab: dict[int, bytes], n: int = 20) -> None:
    print(f"\n── 词表（共 {len(vocab)} 项，显示 ID 256 起的合并 token）──")
    shown = 0
    for idx in sorted(vocab):
        if idx < 256:
            continue
        try:
            display = vocab[idx].decode("utf-8")
        except UnicodeDecodeError:
            display = repr(vocab[idx])
        print(f"  [{idx:5d}] {display!r}")
        shown += 1
        if shown >= n:
            break


# ──────────────────────────────────────────────
# CLI 入口
# ──────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Byte-Pair Encoding (BPE) Tokenizer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", required=True, help="训练语料文本文件路径")
    parser.add_argument("--vocab-size", type=int, default=500, help="最终词表大小（默认 500）")
    parser.add_argument(
        "--special-tokens",
        nargs="*",
        default=["<|endoftext|>"],
        help="特殊 token 列表（默认 ['<|endoftext|>']）",
    )
    parser.add_argument("--vocab-out", default="vocab.txt", help="词表输出文件（默认 vocab.txt）")
    parser.add_argument("--merges-out", default="merges.txt", help="merges 输出文件（默认 merges.txt）")
    parser.add_argument("--encode", metavar="TEXT", help="训练完成后对该文本进行编码并输出")
    parser.add_argument("--decode", metavar="IDS", help="对逗号分隔的 token ID 列表解码")
    parser.add_argument("--show-vocab", action="store_true", help="打印部分合并后的词表")
    args = parser.parse_args()

    # ── 检查依赖 ───────────────────────────────────────────────────────────────
    try:
        import regex  # noqa: F401
    except ImportError:
        sys.exit("请先安装 regex 包：pip install regex")

    if not os.path.isfile(args.input):
        sys.exit(f"文件不存在：{args.input}")

    # ── 训练 ───────────────────────────────────────────────────────────────────
    print(f"正在训练 BPE tokenizer...")
    print(f"  语料文件 : {args.input}  ({os.path.getsize(args.input):,} bytes)")
    print(f"  目标词表 : {args.vocab_size}")
    print(f"  特殊 token: {args.special_tokens}")

    import time
    t0 = time.perf_counter()
    vocab, merges = train_bpe(
        input_path=args.input,
        vocab_size=args.vocab_size,
        special_tokens=args.special_tokens,
    )
    elapsed = time.perf_counter() - t0

    print(f"\n训练完成！耗时 {elapsed:.2f} 秒")
    print(f"  实际词表大小 : {len(vocab)}")
    print(f"  合并操作次数 : {len(merges)}")

    lid, lbytes = _longest_token(vocab)
    try:
        ldisplay = lbytes.decode("utf-8")
    except UnicodeDecodeError:
        ldisplay = repr(lbytes)
    print(f"  最长 token   : [{lid}] {ldisplay!r}  ({len(lbytes)} 字节)")

    # ── 保存 ───────────────────────────────────────────────────────────────────
    save_vocab(vocab, args.vocab_out)
    save_merges(merges, args.merges_out)
    print(f"\n词表已保存至  : {args.vocab_out}")
    print(f"Merges 已保存 : {args.merges_out}")

    # ── 可选：打印词表样本 ─────────────────────────────────────────────────────
    if args.show_vocab:
        _show_vocab_sample(vocab)

    # ── 可选：编码演示 ─────────────────────────────────────────────────────────
    if args.encode:
        tok = Tokenizer(vocab, merges, special_tokens=args.special_tokens)
        ids = tok.encode(args.encode)
        print(f"\n编码文本 : {args.encode!r}")
        print(f"Token IDs: {ids}")
        print(f"解码验证 : {tok.decode(ids)!r}")

    # ── 可选：解码演示 ─────────────────────────────────────────────────────────
    if args.decode:
        tok = Tokenizer(vocab, merges, special_tokens=args.special_tokens)
        ids = [int(x.strip()) for x in args.decode.split(",")]
        print(f"\n解码 IDs : {ids}")
        print(f"解码结果 : {tok.decode(ids)!r}")


if __name__ == "__main__":
    main()
