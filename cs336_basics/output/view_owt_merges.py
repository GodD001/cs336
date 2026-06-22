"""
查看 / 分析 / 导出 OWT BPE 训练产出的 merges 和 vocab。

用法示例：
    python view_owt_merges.py                      # 默认：摘要 + 前20条 merge + 统计
    python view_owt_merges.py --head 50            # 打印前 50 条 merge
    python view_owt_merges.py --export-json         # 导出可读 json/txt
    python view_owt_merges.py --search ing          # 搜索包含 "ing" 的 token
    python view_owt_merges.py --vocab owt_vocab.pkl --merges owt_merges.pkl
"""
import argparse
import json
import os
import pickle
from collections import Counter


# ──────────────────────────────────────────────────────────────────────────────
# 加载
# ──────────────────────────────────────────────────────────────────────────────
def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def bytes_to_readable(b: bytes) -> str:
    """把 bytes 转成人类可读形式：可解码的显示文本，不可解码的用 repr。"""
    try:
        s = b.decode("utf-8")
        # 把不可见字符显示出来
        return repr(s)  # repr 会把空格/换行等转义，便于阅读
    except UnicodeDecodeError:
        return repr(b)


# ──────────────────────────────────────────────────────────────────────────────
# 1. 打印前 N 条 merge
# ──────────────────────────────────────────────────────────────────────────────
def print_head(merges, n):
    print(f"\n{'='*70}")
    print(f"前 {min(n, len(merges))} 条 merge（按创建顺序）")
    print(f"{'='*70}")
    for i, (a, b) in enumerate(merges[:n]):
        merged = a + b
        print(
            f"  {i:5d}. {bytes_to_readable(a):>18s} + {bytes_to_readable(b):<18s} "
            f"→ {bytes_to_readable(merged)}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# 2. 统计 + 分析
# ──────────────────────────────────────────────────────────────────────────────
def analyze(vocab, merges):
    print(f"\n{'='*70}")
    print("统计与分析")
    print(f"{'='*70}")

    # 基本信息
    print(f"  vocab 大小:        {len(vocab):,} 个 token")
    print(f"  merges 数量:       {len(merges):,} 条")
    print(f"  理论关系校验:      256 + {len(merges)} (+special) "
          f"≈ {len(vocab)} {'✓' if 256 + len(merges) <= len(vocab) else '✗'}")

    # 所有 token 的字节长度分布
    token_lengths = [len(tok) for tok in vocab.values()]
    print(f"\n  token 字节长度: min={min(token_lengths)}, "
          f"max={max(token_lengths)}, "
          f"平均={sum(token_lengths)/len(token_lengths):.2f}")

    len_dist = Counter(token_lengths)
    print(f"  长度分布（长度: 数量）:")
    for length in sorted(len_dist.keys()):
        bar = "█" * min(50, len_dist[length] * 50 // max(len_dist.values()))
        print(f"    {length:3d}: {len_dist[length]:6,d}  {bar}")

    # 最长的 token
    print(f"\n  Top-15 最长 token:")
    top_long = sorted(vocab.items(), key=lambda kv: len(kv[1]), reverse=True)[:15]
    for tid, tok in top_long:
        print(f"    id={tid:6d}  len={len(tok):3d}  {bytes_to_readable(tok)}")

    # 最长的 token 是否"make sense"
    longest = max(vocab.values(), key=len)
    print(f"\n  最长 token（{len(longest)} bytes）: {bytes_to_readable(longest)}")
    try:
        decoded = longest.decode("utf-8")
        if decoded.strip() and (decoded.isascii() and decoded.replace(" ", "").isalpha()):
            print(f"    → 看起来是一个常见英文词/词组，合理 ✓")
        else:
            print(f"    → 含特殊字符或非字母，需具体判断")
    except UnicodeDecodeError:
        print(f"    → 无法 UTF-8 解码（可能是多字节序列的片段）")

    # 含空格前缀的 token 占比（GPT-2 风格 tokenizer 的典型特征）
    space_prefixed = sum(
        1 for tok in vocab.values() if tok.startswith(b" ")
    )
    print(f"\n  以空格开头的 token: {space_prefixed:,} "
          f"({space_prefixed/len(vocab)*100:.1f}%)  "
          f"← GPT-2 风格预分词的典型特征")

    # 纯 ASCII vs 含非 ASCII 字节
    non_ascii = sum(
        1 for tok in vocab.values() if any(byte > 127 for byte in tok)
    )
    print(f"  含非 ASCII 字节的 token: {non_ascii:,} "
          f"({non_ascii/len(vocab)*100:.1f}%)")


# ──────────────────────────────────────────────────────────────────────────────
# 3. 搜索包含某子串的 token
# ──────────────────────────────────────────────────────────────────────────────
def search(vocab, query: str):
    print(f"\n{'='*70}")
    print(f"搜索包含 '{query}' 的 token")
    print(f"{'='*70}")
    q = query.encode("utf-8")
    hits = [(tid, tok) for tid, tok in vocab.items() if q in tok]
    hits.sort(key=lambda kv: len(kv[1]))
    if not hits:
        print(f"  没有找到包含 '{query}' 的 token")
        return
    print(f"  找到 {len(hits)} 个:")
    for tid, tok in hits[:50]:
        print(f"    id={tid:6d}  {bytes_to_readable(tok)}")
    if len(hits) > 50:
        print(f"    ... 还有 {len(hits)-50} 个未显示")


# ──────────────────────────────────────────────────────────────────────────────
# 4. 导出为可读文本 / json
# ──────────────────────────────────────────────────────────────────────────────
def export(vocab, merges, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # merges → 可读 txt（每行一条）
    merges_txt = os.path.join(out_dir, "owt_merges_readable.txt")
    with open(merges_txt, "w", encoding="utf-8") as f:
        f.write("# BPE merges (创建顺序)\n")
        f.write("# 格式: <token1> <token2>  ->  <merged>\n\n")
        for a, b in merges:
            f.write(
                f"{bytes_to_readable(a)} {bytes_to_readable(b)}  ->  "
                f"{bytes_to_readable(a + b)}\n"
            )
    print(f"  ✓ merges 已导出: {merges_txt}")

    # vocab → json（bytes 用 latin-1 编码成字符串以可逆保存）
    vocab_json = os.path.join(out_dir, "owt_vocab_readable.json")
    vocab_serializable = {
        str(tid): {
            "bytes_latin1": tok.decode("latin-1"),  # 可逆：latin-1 不会丢字节
            "readable": bytes_to_readable(tok),
            "length": len(tok),
        }
        for tid, tok in vocab.items()
    }
    with open(vocab_json, "w", encoding="utf-8") as f:
        json.dump(vocab_serializable, f, ensure_ascii=False, indent=2)
    print(f"  ✓ vocab 已导出: {vocab_json}")


# ──────────────────────────────────────────────────────────────────────────────
# main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="查看/分析/导出 OWT BPE merges 和 vocab")
    parser.add_argument("--vocab", default="owt_vocab.pkl", help="vocab pickle 路径")
    parser.add_argument("--merges", default="owt_merges.pkl", help="merges pickle 路径")
    parser.add_argument("--head", type=int, default=20, help="打印前 N 条 merge")
    parser.add_argument("--search", type=str, default=None, help="搜索包含该子串的 token")
    parser.add_argument("--export-json", action="store_true", help="导出可读 txt/json")
    parser.add_argument("--export-dir", default="readable_output", help="导出目录")
    parser.add_argument("--no-analyze", action="store_true", help="跳过统计分析")
    args = parser.parse_args()

    # 加载
    if not os.path.exists(args.vocab):
        print(f"找不到 vocab 文件: {args.vocab}")
        return
    if not os.path.exists(args.merges):
        print(f"找不到 merges 文件: {args.merges}")
        return

    vocab = load_pickle(args.vocab)
    merges = load_pickle(args.merges)
    print(f"已加载 vocab ({len(vocab):,} tokens) 和 merges ({len(merges):,} 条)")

    # 1. 打印前 N 条
    print_head(merges, args.head)

    # 2. 统计分析
    if not args.no_analyze:
        analyze(vocab, merges)

    # 3. 搜索
    if args.search:
        search(vocab, args.search)

    # 4. 导出
    if args.export_json:
        print(f"\n{'='*70}")
        print("导出可读文件")
        print(f"{'='*70}")
        export(vocab, merges, args.export_dir)


if __name__ == "__main__":
    main()