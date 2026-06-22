import pickle

# 加载词表文件
with open("vocab.pkl", "rb") as f:
    vocab = pickle.load(f)

# 词表通常是一个 {id: token_bytes} 的字典
print(f"词表总大小: {len(vocab)} 个 Token")

# 按 ID 排序并打印前 50 个，这样能看到从基础字符到子词的演变
print("\n前 50 个词表项 (ID: Token):")
for i in range(9000,10000):
    token = vocab.get(i)
    # 将 bytes 转为字符串，忽略无法解析的字符
    token_str = token.decode('utf-8', errors='replace') if isinstance(token, bytes) else str(token)
    print(f"{i}: {token_str!r}") # !r 会显示引号，方便看到空格等字符

# 如果你想查找特定 token (比如看看有没有你刚才发现的 longest token)
# print(f"\n查找 'enthusiastically': {list(vocab.values()).count(b'enthusiastically')}")