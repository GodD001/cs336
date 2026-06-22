import collections
import heapq
import regex as re
import time
import os
import multiprocessing
from tqdm import tqdm

PAT = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

CHUNK_TARGET_BYTES = 50 * 1024 * 1024  # 50MB


# ══════════════════════════════════════════════════════════════════════════════
# 阶段 1: 并行预分词（与之前完全相同，未改动）
# ══════════════════════════════════════════════════════════════════════════════
def _pretokenize_chunk(args):
    input_path, start, end, special_tokens = args

    with open(input_path, "rb") as fp:
        fp.seek(start)
        chunk_bytes = fp.read(end - start)

    text = chunk_bytes.decode("utf-8", errors="replace")
    del chunk_bytes

    local_counts = collections.defaultdict(int)

    if special_tokens:
        special_pattern = "|".join(re.escape(s) for s in special_tokens)
        segments = re.split(special_pattern, text)
    else:
        segments = [text]
    del text

    for segment in segments:
        if not segment:
            continue
        for m in PAT.finditer(segment):
            token_bytes = tuple(bytes([b]) for b in m.group().encode("utf-8"))
            local_counts[token_bytes] += 1

    return local_counts


def _find_many_boundaries(input_path, special_token: bytes, target_bytes: int) -> list[int]:
    file_size = os.path.getsize(input_path)
    boundaries = [0]

    with open(input_path, "rb") as fp:
        pos = 0
        while pos < file_size:
            target = pos + target_bytes
            if target >= file_size:
                break
            fp.seek(target)
            buf = fp.read(1024 * 1024)
            idx = buf.find(special_token)
            if idx == -1:
                next_pos = target
            else:
                next_pos = target + idx
            if next_pos <= pos:
                next_pos = target
            boundaries.append(next_pos)
            pos = next_pos

    boundaries.append(file_size)
    boundaries = sorted(set(boundaries))
    return boundaries


# ══════════════════════════════════════════════════════════════════════════════
# 阶段 2: 堆优化的辅助函数
# ══════════════════════════════════════════════════════════════════════════════
class _MaxHeapItem:
    """
    堆元素：按 (count, pair) 取最大。
    Python heapq 是最小堆，所以这里反转比较逻辑：
      - count 大的优先
      - count 相同时，pair 字典序大的优先（与作业的 tie-breaking 一致）
    """
    __slots__ = ("count", "pair")

    def __init__(self, count, pair):
        self.count = count
        self.pair = pair

    def __lt__(self, other):
        # 我们要最大堆，所以 "更优" 的元素应被视为 "更小"
        if self.count != other.count:
            return self.count > other.count        # count 大的排前面
        return self.pair > other.pair              # 字典序大的排前面


def _get_stats_and_heap(word_counts: dict):
    """初始化完整 stats、倒排索引，并建堆。"""
    stats = collections.defaultdict(int)
    pair_to_words = collections.defaultdict(set)

    for word, count in word_counts.items():
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            stats[pair] += count
            pair_to_words[pair].add(word)

    # 用当前真实 count 建堆
    heap = [_MaxHeapItem(c, p) for p, c in stats.items()]
    heapq.heapify(heap)

    return stats, pair_to_words, heap


def _update_stats_incremental(
    word_counts, stats, pair_to_words, heap, best_pair, new_token
):
    """
    合并 best_pair → new_token，增量更新 stats / 倒排索引，
    并对所有 count 发生变化的 pair push 新堆记录（惰性删除策略）。
    """
    A, B = best_pair
    affected_words = list(pair_to_words.get(best_pair, set()))

    # 记录本轮所有 count 发生变化的 pair，最后统一 push（去重）
    changed_pairs = set()

    for old_word in affected_words:
        count = word_counts.get(old_word, 0)
        if count == 0:
            continue

        new_word = []
        i = 0
        while i < len(old_word):
            if i < len(old_word) - 1 and old_word[i] == A and old_word[i + 1] == B:
                new_word.append(new_token)
                i += 2
            else:
                new_word.append(old_word[i])
                i += 1
        new_word = tuple(new_word)

        if new_word == old_word:
            continue

        # 移除旧 word 的 pair 贡献
        del word_counts[old_word]
        for j in range(len(old_word) - 1):
            p = (old_word[j], old_word[j + 1])
            stats[p] -= count
            changed_pairs.add(p)
            if stats[p] <= 0:
                del stats[p]
            pair_to_words[p].discard(old_word)
            if not pair_to_words[p]:
                del pair_to_words[p]

        # 加入新 word 的 pair 贡献
        word_counts[new_word] = word_counts.get(new_word, 0) + count
        for j in range(len(new_word) - 1):
            p = (new_word[j], new_word[j + 1])
            stats[p] = stats.get(p, 0) + count
            changed_pairs.add(p)
            if p not in pair_to_words:
                pair_to_words[p] = set()
            pair_to_words[p].add(new_word)

    # 对所有变化的 pair push 当前真实 count（旧的过时记录留在堆里，弹出时校验丢弃）
    for p in changed_pairs:
        c = stats.get(p, 0)
        if c > 0:
            heapq.heappush(heap, _MaxHeapItem(c, p))


def _pop_best_pair(heap, stats):
    """
    从堆弹出 best_pair，惰性删除过时记录。
    校验：堆顶 count 必须等于 stats 中的真实 count，否则丢弃继续弹。
    返回 best_pair，若堆空返回 None。
    """
    while heap:
        item = heapq.heappop(heap)
        true_count = stats.get(item.pair, 0)
        if item.count == true_count and true_count > 0:
            return item.pair
        # 否则是过时记录，丢弃，继续
    return None


# ══════════════════════════════════════════════════════════════════════════════
# 主函数
# ══════════════════════════════════════════════════════════════════════════════
class Solution:
    def train_bpe(
        self,
        input_path: str,
        vocab_size: int,
        special_tokens: list[str],
    ) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

        start_total = time.time()

        vocab = {i: bytes([i]) for i in range(256)}
        current_id = 256
        for token in special_tokens:
            vocab[current_id] = token.encode("utf-8")
            current_id += 1

        num_merges = vocab_size - len(vocab)
        if num_merges <= 0:
            return vocab, []

        # ── 阶段 1: 并行预分词 ────────────────────────────────────────────
        print("阶段 1: 并行预分词...")
        t1 = time.time()

        boundary_token = special_tokens[0].encode("utf-8") if special_tokens else b"\n"
        num_workers = max(1, os.cpu_count() - 1)

        boundaries = _find_many_boundaries(input_path, boundary_token, CHUNK_TARGET_BYTES)
        args_list = [
            (input_path, start, end, special_tokens)
            for start, end in zip(boundaries[:-1], boundaries[1:])
            if end > start
        ]
        print(f"  切分为 {len(args_list)} 个 chunk，使用 {num_workers} 个进程")

        word_counts = collections.defaultdict(int)
        with multiprocessing.Pool(processes=num_workers) as pool:
            for local_counts in tqdm(
                pool.imap_unordered(_pretokenize_chunk, args_list, chunksize=1),
                total=len(args_list),
                unit="chunk",
            ):
                for word, cnt in local_counts.items():
                    word_counts[word] += cnt

        print(f"  完成，耗时 {time.time() - t1:.1f}s，unique pre-tokens: {len(word_counts):,}")

        # ── 阶段 2: BPE 合并（堆优化 + 增量更新）────────────────────────
        print("阶段 2: BPE 合并（堆优化）...")
        t2 = time.time()

        stats, pair_to_words, heap = _get_stats_and_heap(word_counts)
        print(f"  初始 P (pair 种类数) = {len(stats):,}")

        merges = []

        with tqdm(total=num_merges, unit="merge") as pbar:
            while len(merges) < num_merges:
                best_pair = _pop_best_pair(heap, stats)
                if best_pair is None:
                    break  # 堆空，无更多可合并

                new_token = best_pair[0] + best_pair[1]
                merges.append(best_pair)
                vocab[current_id] = new_token
                current_id += 1

                _update_stats_incremental(
                    word_counts, stats, pair_to_words, heap, best_pair, new_token
                )

                pbar.update(1)
                pbar.set_postfix({"vocab": len(vocab), "heap": len(heap)})

        print(f"  完成，耗时 {time.time() - t2:.1f}s")
        print(f"总耗时 {time.time() - start_total:.1f}s")

        return vocab, merges