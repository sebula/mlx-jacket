"""Experts from the disk, for mixture-of-experts models that are larger than the memory there is.

``stream(model, share)`` keeps that share of each layer's experts in memory. The others stay in the model's own files and are
read when a word needs them; those not used for longest make room. It is for models that were loaded from safetensors files
with all experts of a layer in one tensor, as MLX's models have them. Which expert runs is as ever: only speed changes.

Such a layer works on the Mac and on the card: it goes there with its part of the experts, and the card's program reads the
others from the disk by itself."""

import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import mlx.nn as nn
import numpy as np

READERS = 8  # one at a time, an SSD gives less than half of what it can
_pool = None
_heads = {}  # file -> where its tensors are


def _where(file, name):
    if file not in _heads:
        with open(file, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            _heads[file] = {k: (8 + n + v["data_offsets"][0], v["shape"]) for k, v in json.loads(f.read(n)).items() if k != "__metadata__"}
    return _heads[file][name]


class Experts(nn.Module):
    """Takes the place of a layer's experts (mlx-lm's SwitchGLU and the like), which it has inside with fewer of them."""

    def __init__(self, inner, parts, count, places):
        super().__init__()
        self.inner = inner
        self._parts = parts  # (path in inner, file, where it starts, bytes of one expert, its shape, data type)
        self._count = count
        self._in = {}  # expert -> its place, the one used last at the end
        self._free = list(range(places))
        self.hits = self.misses = self.read = 0

    def _bring(self, wanted):
        """These experts, at most as many as there are places, are in memory after this."""
        global _pool
        for e in wanted:
            if e in self._in:
                self._in[e] = self._in.pop(e)
        new = [e for e in wanted if e not in self._in]
        self.hits += len(wanted) - len(new)
        self.misses += len(new)
        if not new:
            return
        while len(self._free) < len(new):
            self._free.append(self._in.pop(next(iter(self._in))))
        at = [self._free.pop() for _ in new]
        if _pool is None:
            _pool = ThreadPoolExecutor(READERS)
        files, jobs, made = {}, [], []
        try:
            for path, file, start, size, shape, kind in self._parts:
                f = files[file] = files[file] if file in files else os.open(file, os.O_RDONLY)
                data = np.empty((len(new), size), np.uint8)
                made.append(data)
                jobs += [_pool.submit(_read, f, data[i], start + e * size) for i, e in enumerate(new)]
            for j in jobs:
                j.result()
        finally:
            for j in jobs:
                j.cancel()
            for j in jobs:
                j.cancelled() or j.exception()
            for f in files.values():
                os.close(f)
        where, whole = mx.array(at), []
        for (path, _, _, size, shape, kind), data in zip(self._parts, made):
            m = self.inner
            *way, last = path.split(".")
            for w in way:
                m = m[w]
            m[last][where] = mx.array(data).view(getattr(mx, kind)).reshape(len(new), *shape)
            whole.append(m[last])
            self.read += data.nbytes
        mx.eval(whole)  # in place: nothing else has them now
        for e, a in zip(new, at):
            self._in[e] = a

    def _run(self, x, indices, wanted):
        self._bring(wanted)
        table = np.zeros(self._count, np.int32)
        for e in wanted:
            table[e] = self._in[e]
        return self.inner(x, mx.array(table)[indices])

    def __call__(self, x, indices):
        wanted = [int(e) for e in np.unique(np.array(indices.astype(mx.int32)))]
        places = len(self._in) + len(self._free)
        if len(wanted) <= places:
            return self._run(x, indices, wanted)
        # A long prompt needs more of them than there is room for: word by expert, sorted, so each is read once.
        *lead, k = indices.shape
        x, flat = x.reshape(-1, x.shape[-1]), indices.flatten()
        order = mx.argsort(flat)
        flat, back = flat[order], mx.argsort(order)
        ends = np.searchsorted(np.array(flat.astype(mx.int32)), np.array(wanted), side="right")
        out, start = [], 0
        for i in range(0, len(wanted), places):
            part, end = wanted[i:i + places], int(ends[min(i + places, len(wanted)) - 1])
            out.append(self._run(x[order[start:end] // k], flat[start:end, None], part)[:, 0])
            mx.eval(out[-1])  # before its experts make room
            start = end
        return mx.concatenate(out)[back].reshape(*lead, k, -1)


def _read(f, into, at):
    view = memoryview(into)
    while view:
        n = os.preadv(f, [view], at)
        if not n:
            raise OSError("The model's file is shorter than it was.")
        view, at = view[n:], at + n


def _holders(model):
    """(what holds it, its name there, the experts) for every layer's experts."""
    for m in model.modules():
        for name, v in m.items():
            if isinstance(v, nn.Module) and type(v).__name__ in ("SwitchGLU", "SwitchMLP"):
                yield m, name, v


def stream(model, share, files):
    """See above. ``files``: id of an array -> (weak reference to it, file, name). Returns how many layers do it now."""
    from mlx.utils import tree_flatten
    done = 0
    for holder, name, inner in list(_holders(model)):
        arrays = tree_flatten(inner.parameters())
        found = [files.get(id(v), (None, None, None)) for _, v in arrays]
        count = {v.shape[0] for _, v in arrays}
        if len(count) != 1 or any(r is None or r() is not v for (r, _, _), (_, v) in zip(found, arrays)):
            continue  # not from a file as it is there
        count = count.pop()
        places = min(count, max(1, round(count * share)))
        parts = []
        for (path, v), (_, file, key) in zip(arrays, found):
            start, shape = _where(file, key)
            if list(shape) != list(v.shape):
                break
            parts.append((path, file, start, v.nbytes // count, tuple(v.shape[1:]), str(v.dtype).split(".")[-1]))
        if len(parts) < len(arrays) or places == count:
            continue
        for path, v in arrays:
            m = inner
            *way, last = path.split(".")
            for w in way:
                m = m[w]
            m[last] = mx.zeros((places, *v.shape[1:]), v.dtype)
        new = Experts(inner, parts, count, places)
        new.train(inner.training)
        holder[name] = new
        mx.eval(new.parameters())
        done += 1
    return done
