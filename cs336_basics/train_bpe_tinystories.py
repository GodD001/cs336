import time
import os
import psutil
import pickle
from train_bpe import Solution # 假设你的类在 train_bpe.py 中

def run_tinystories_benchmark():
    sol = Solution()
    # 获取当前进程以便监测内存
    process = psutil.Process(os.getpid())
    
    start_time = time.perf_counter()
    
    # 执行训练
    # 执行训练
    vocab, merges = sol.train_bpe(
        input_path=r"C:\Users\lcd001\OneDrive\Desktop\python\assignment1-basics\data\TinyStoriesV2-GPT4-train.txt", 
        vocab_size=10000, 
        special_tokens=["<|endoftext|>"]
    )
        
    end_time = time.perf_counter()
    peak_memory = process.memory_info().rss / (1024**3) # 转为 GB
    
    # 序列化到磁盘
    with open("vocab.pkl", "wb") as f: pickle.dump(vocab, f)
    with open("merges.pkl", "wb") as f: pickle.dump(merges, f)
    
    # 计算最长 token
    longest_token = max([b.decode('utf-8', errors='ignore') for b in vocab.values()], key=len)
    
    print(f"Time: {end_time - start_time:.2f}s")
    print(f"Memory: {peak_memory:.2f} GB")
    print(f"Longest token: {longest_token}")

if __name__ == "__main__":
    run_tinystories_benchmark()