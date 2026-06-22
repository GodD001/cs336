"""
总结 OWT BPE tokenizer 学到了哪些词。

用法：
    python view_owt_vocab.py                  # 总结视图（概览 + 分层样本）
    python view_owt_vocab.py --search ing     # 搜含 "ing" 的词
    python view_owt_vocab.py --top 50         # 列出最长的 50 个
    python view_owt_vocab.py --sample 30      # 每个长度组多展示几个（默认15）
    python view_owt_vocab.py --export         # 导出全部到 txt
"""
import argparse
import os
import pickle
import random
from collections import defaultdict


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def readable(b: bytes) -> str:
    """token 转可读形式，空格标成 ␣ 看清词边界。"""
    try:
        return b.decode("utf-8").replace(" ", "␣")
    except UnicodeDecodeError:
        return f"<{b.hex()}>"


def is_word_like(b: bytes) -> bool:
    """判断是否是'像词'的 token（纯字母，可带前导空格）。"""
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return False
    s = s.lstrip(" ")
    return len(s) > 0 and s.isalpha()


def print_grid(tokens, cols=5, cell_w=18):
    """多列打印一组 token。"""
    line = []
    for tok in tokens:
        cell = readable(tok)
        if len(cell) > cell_w - 2:
            cell = cell[: cell_w - 3] + "…"
        line.append(cell.ljust(cell_w))
        if len(line) == cols:
            print("    " + "".join(line))
            line = []
    if line:
        print("    " + "".join(line))


# ──────────────────────────────────────────────────────────────────────────────
# 总结视图
# ──────────────────────────────────────────────────────────────────────────────
def summary(vocab, sample_n):
    print("=" * 70)
    print("OWT BPE Tokenizer 词表总结")
    print("=" * 70)

    total = len(vocab)
    multi = [(i, t) for i, t in vocab.items() if len(t) >= 2]  # 合并出的 token
    word_like = [t for i, t in multi if is_word_like(t)]
    space_word = [t for t in word_like if t.startswith(b" ")]

    # ── 概览 ────────────────────────────────────────────────────────────
    print(f"\n【概览】")
    print(f"  总 token 数:        {total:,}")
    print(f"  单字节(基础字节表): 256")
    print(f"  合并产生的 token:   {len(multi):,}")
    print(f"  其中'像词'的:       {len(word_like):,} "
          f"({len(word_like)/max(len(multi),1)*100:.0f}%)")
    print(f"  以空格开头的词:     {len(space_word):,} "
          f"(GPT-2 风格：词通常带前导空格)")

    # ── 长度分组统计 ────────────────────────────────────────────────────
    by_len = defaultdict(list)
    for i, t in multi:
        by_len[len(t)].append(t)

    print(f"\n【按长度分布】（仅合并产生的 token）")
    for length in sorted(by_len.keys()):
        cnt = len(by_len[length])
        bar = "█" * min(40, cnt * 40 // max(len(v) for v in by_len.values()))
        print(f"    {length:2d} 字节: {cnt:6,d}  {bar}")

    # ── 最长的 token（最有代表性，看学到了哪些完整长词）──────────────────
    print(f"\n【最长的 {sample_n} 个 token】← tokenizer 学到的最完整的词/词组")
    longest = sorted(multi, key=lambda kv: len(kv[1]), reverse=True)[:sample_n]
    print_grid([t for i, t in longest])

    # ── 各长度组随机抽样 ────────────────────────────────────────────────
    print(f"\n【各长度组样本】（每组随机抽 {min(sample_n, 12)} 个，感受典型 token）")
    rng = random.Random(0)
    for length in sorted(by_len.keys()):
        if length < 2:
            continue
        group = by_len[length]
        sample = rng.sample(group, min(len(group), min(sample_n, 12)))
        sample.sort()
        print(f"\n  ── {length} 字节 (共 {len(group):,} 个) ──")
        print_grid(sample, cols=6, cell_w=14)

    print(f"\n{'='*70}")
    print(f"提示: 用 --top N 看最长的，--search XX 搜词，--export 导出全部")


def show_top(vocab, n):
    multi = [(i, t) for i, t in vocab.items() if len(t) >= 2]
    longest = sorted(multi, key=lambda kv: len(kv[1]), reverse=True)[:n]
    print(f"最长的 {len(longest)} 个 token：\n")
    print_grid([t for i, t in longest], cols=5, cell_w=18)


def search(vocab, query):
    q = query.encode("utf-8")
    hits = [(i, t) for i, t in vocab.items() if q in t]
    hits.sort(key=lambda kv: len(kv[1]))
    print(f"含 '{query}' 的 token 共 {len(hits)} 个：\n")
    print_grid([t for i, t in hits], cols=5, cell_w=18)


def export(vocab):
    multi = sorted(
        [(i, t) for i, t in vocab.items() if len(t) >= 2],
        key=lambda kv: (-len(kv[1]), kv[1]),
    )
    out = "vocab_words.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"# BPE tokenizer 学到的 token（按长度降序）\n")
        f.write(f"# 空格显示为 ␣\n# 格式: 长度  id  词\n\n")
        for tid, tok in multi:
            f.write(f"{len(tok):3d}  id={tid:<6d}  {readable(tok)}\n")
    print(f"✓ 已导出 {len(multi):,} 个 token 到 {out}")


def main():
    p = argparse.ArgumentParser(description="总结 BPE tokenizer 学到了哪些词")
    p.add_argument("--vocab", default="owt_vocab.pkl")
    p.add_argument("--sample", type=int, default=15, help="每组展示多少个样本")
    p.add_argument("--top", type=int, default=None, help="只列最长的 N 个")
    p.add_argument("--search", type=str, default=None, help="搜索包含该子串的词")
    p.add_argument("--export", action="store_true", help="导出全部到 txt")
    args = p.parse_args()

    if not os.path.exists(args.vocab):
        print(f"找不到 vocab 文件: {args.vocab}")
        return

    vocab = load_pickle(args.vocab)

    if args.top:
        show_top(vocab, args.top)
    elif args.search:
        search(vocab, args.search)
    elif args.export:
        export(vocab)
    else:
        summary(vocab, args.sample)


if __name__ == "__main__":
    main()