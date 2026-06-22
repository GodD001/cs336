import pickle

# 加载文件
with open("merges.pkl", "rb") as f:
    merges = pickle.load(f)

# merges 通常是一个字典或列表
# 如果是字典，key 是合并对，value 是权重或索引
# 如果是列表，则是按顺序进行的合并对
print(f"总共进行了 {len(merges)} 次合并。")
print("前 20 次合并记录如下：")

# 如果 merges 是字典，展示前 20 个
if isinstance(merges, dict):
    for i, (pair, new_token) in enumerate(list(merges.items())[:20]):
        print(f"{i+1}: {pair} -> {new_token}")
else:
    # 如果是列表，展示前 20 个
    for i, pair in enumerate(merges[:20]):
        print(f"{i+1}: {pair}")