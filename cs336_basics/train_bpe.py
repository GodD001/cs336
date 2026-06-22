import collections
import regex as re

class Solution:
    def train_bpe(self, input_path: str, vocab_size: int, special_tokens: list[str]) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
        # 1. 严格使用文档定义的 PAT 正则
        pat = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
        
        # 2. 初始化词表并加入特殊 Token
        # 必须先预留这些 ID，确保最终词表大小等于 vocab_size
        vocab = {i: bytes([i]) for i in range(256)}
        current_id = 256
        for token in special_tokens:
            vocab[current_id] = token.encode('utf-8')
            current_id += 1
            
        with open(input_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # 3. 按特殊 Token 切分并进行预分词
        special_pattern = '|'.join(map(re.escape, special_tokens))
        segments = re.split(f'({special_pattern})', text)
        
        word_counts = collections.defaultdict(int)
        for segment in segments:
            if not segment: continue
            if segment in special_tokens:
                word_counts[(segment.encode('utf-8'),)] += 1
            else:
                for token in pat.findall(segment):
                    word_counts[tuple(bytes([b]) for b in token.encode('utf-8'))] += 1

        # 4. BPE 训练循环
        merges = []
        while len(vocab) < vocab_size:
            # 统计相邻对频率
            stats = collections.defaultdict(int)
            for word, count in word_counts.items():
                for i in range(len(word) - 1):
                    pair = (word[i], word[i+1])
                    stats[pair] += count
            
            if not stats:
                break
                
            # 找最高频，并列时按字典序处理
            best_pair = max(stats, key=lambda p: (stats[p], p))
            merges.append(best_pair)
            
            # 将合并后的新 token 加入词表
            new_token = best_pair[0] + best_pair[1]
            vocab[current_id] = new_token
            current_id += 1
            
            # 更新词频表 (虽然这里还没做增量更新优化，但逻辑保证正确)
            new_word_counts = collections.defaultdict(int)
            for word, count in word_counts.items():
                new_word = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and (word[i], word[i+1]) == best_pair:
                        new_word.append(new_token)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                new_word_counts[tuple(new_word)] += count
            word_counts = new_word_counts
            
        return vocab, merges