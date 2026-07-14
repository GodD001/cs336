# make_tiny.py
import numpy as np

rng = np.random.default_rng(0)
tokens = rng.integers(0, 1000, size=50_000, dtype=np.uint16)  # vocab=1000，token∈[0,1000)
tokens.tofile("tiny.bin")
print(tokens.dtype, tokens.shape, tokens.max())   # uint16 (50000,) 999