"""named.py: a model of the shape that picture models have: its layers are called by name"""
import mlx.nn as nn

class Named(nn.Module):
    def __init__(s, n=5): super().__init__(); s.blocks = [NamedBlock() for _ in range(n)]; s.out = nn.Linear(64, 64)
    def __call__(s, x, t):
        keep = []
        for b in s.blocks: x = b(x=x, mask=None, t=t); keep.append(x) if s.out.bias.size == 0 else None
        return s.out(x)
class NamedBlock(nn.Module):
    def __init__(s): super().__init__(); s.a = nn.Linear(64, 64); s.n = nn.RMSNorm(64)
    def __call__(s, x, mask, t): return x + s.a(s.n(x)) * t
class Pair(nn.Module):  # two arrays go from layer to layer, through a function in between
    def __init__(s, n=5): super().__init__(); s.blocks = [PairBlock() for _ in range(n)]
    def __call__(s, x, y, keep=None):
        for i, b in enumerate(s.blocks):
            y, x = Pair.one(b, i, x=x, y=y)
            if keep is not None: keep.append(y)
        return x, y
    @staticmethod
    def one(b, i, x, y): return b(x=x, y=y, i=i)
class PairBlock(nn.Module):
    def __init__(s): super().__init__(); s.a = nn.Linear(64, 64); s.b = nn.Linear(64, 64)
    def __call__(s, x, y, i): return y + s.b(x).mean(1, keepdims=True), x + s.a(y).sum(1, keepdims=True) * 0.1
