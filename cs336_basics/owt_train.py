import time
import os
import psutil
import pickle
from tqdm import tqdm
from train_bpe import Solution

def run_owt_benchmark():
    sol = Solution()
    process = psutil.Process(os.getpid())

    input_path = r"D:\python\assignment1-basics\data\owt_train.txt"
    vocab_size = 32000
    special_tokens = ["<|endoftext|>"]

    print(f"数据集: {input_path}")
    print(f"文件大小: {os.path.getsize(input_path) / 1e9:.2f} GB")
    print(f"目标 vocab size: {vocab_size}")
    print()

    start_time = time.perf_counter()
    vocab, merges = sol.train_bpe(
        input_path=input_path,
        vocab_size=vocab_size,
        special_tokens=special_tokens,
    )
    end_time = time.perf_counter()

    elapsed = end_time - start_time
    peak_memory = process.memory_info().rss / (1024 ** 3)

    # 序列化
    with open("owt_vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    with open("owt_merges.pkl", "wb") as f:
        pickle.dump(merges, f)

    # 分析词表
    longest_token = max(vocab.values(), key=len)
    try:
        longest_decoded = longest_token.decode("utf-8", errors="replace")
    except Exception:
        longest_decoded = repr(longest_token)

    top10 = sorted(vocab.values(), key=len, reverse=True)[:10]

    print(f"耗时:   {elapsed/3600:.2f} 小时 ({elapsed:.1f} 秒)")
    print(f"内存:   {peak_memory:.2f} GB")
    print(f"vocab:  {len(vocab)} 个 token")
    print(f"merges: {len(merges)} 条")
    print()
    print(f"最长 token ({len(longest_token)} bytes): {longest_decoded!r}")
    print()
    print("Top-10 最长 token:")
    for i, tok in enumerate(top10, 1):
        try:
            decoded = tok.decode("utf-8", errors="replace")
        except Exception:
            decoded = repr(tok)
        print(f"  {i:2d}. len={len(tok):3d}  {decoded!r}")

if __name__ == "__main__":
    run_owt_benchmark()