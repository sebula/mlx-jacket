"""Objects between the two programs: pickled, with the arrays beside them in shared memory. Both sides use this file, each with its own MLX."""

import importlib.util
import io
import os
import pickle
import socket
import struct
import sys
import types
from multiprocessing import resource_tracker, shared_memory

import mlx.core as mx
import mlx.nn as nn
import numpy as np


# by one name in both programs: pickle says where its functions are
_spec = importlib.util.spec_from_file_location("mlx_jacket_own", os.path.join(os.path.dirname(__file__), "own.py"))
own = sys.modules["mlx_jacket_own"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(own)


class _Memory(shared_memory.SharedMemory):
    """Shared memory that only we look after. Python watches it too, and would remove it when one of the two programs ends; it can be told
    not to from 3.13 on (``track``)."""

    if sys.version_info >= (3, 13):

        def __init__(self, name=None, create=False, size=0):
            super().__init__(name, create, size, track=False)

    else:

        def __init__(self, name=None, create=False, size=0):
            super().__init__(name, create, size)
            resource_tracker.unregister(self._name, "shared_memory")

        def unlink(self):
            resource_tracker.register(self._name, "shared_memory")  # it takes it off its list again
            super().unlink()


_names = {}
modules = {}  # the card's: key -> module


def _name(f):
    """Where a function that pickle can't name (one that MLX compiled) is found."""
    if id(f) not in _names:
        for m in list(sys.modules.values()):
            n = getattr(m, "__name__", "")
            if n and n != "__main__":
                for k, v in list(getattr(m, "__dict__", {}).items()):
                    if v is f:
                        _names[id(f)] = (f, n, k)
                        return n, k
        raise pickle.PicklingError(f"{f!r} has no name")
    return _names[id(f)][1:]


def _dtype(t):
    n = str(t).split(".")[-1]
    return "bool_" if n == "bool" else n


class _Pickler(pickle.Pickler):
    def __init__(self, file, arrays):
        super().__init__(file, protocol=5)
        self.arrays, self.seen = arrays, {}

    def persistent_id(self, o):
        if isinstance(o, mx.array):
            if id(o) not in self.seen:
                self.seen[id(o)] = len(self.arrays)
                self.arrays.append(o)
            return "a", self.seen[id(o)]
        if isinstance(o, mx.Dtype):
            return "d", _dtype(o)
        if "_jacket" in getattr(o, "__dict__", ()) and isinstance(o, nn.Module):
            return "m", o.__dict__["_jacket"]["key"]  # it is on the card already
        if (k := own.known(o)) is not None:
            return "c", k
        if type(o) is types.FunctionType and (o.__module__ == "__main__" or isinstance(getattr(o, "__wrapped__", None), types.MethodType)):
            return None  # reducer_override
        if type(o).__name__.endswith("gc_func") and type(o) is not types.FunctionType or getattr(o, "_jacket_compiled", False) in (True, "shapeless"):
            return ("f", *_name(o))
        return None

    def reducer_override(self, o):
        return own.reduce(o)


class _Unpickler(pickle.Unpickler):
    def __init__(self, file, arrays):
        super().__init__(file)
        self.arrays = arrays

    def persistent_load(self, p):
        if p[0] == "a":
            return self.arrays[p[1]]
        if p[0] == "d":
            return getattr(mx, p[1])
        if p[0] == "m":
            return modules[p[1]]
        if p[0] == "c":
            return own.find(p[1])
        __import__(p[1])
        return getattr(sys.modules[p[1]], p[2])


def boxes(o, found):
    """The lists and dicts in a call's arguments, in the same order on both sides: a model may put something into them."""
    for v in o.values() if isinstance(o, dict) else o:
        if type(v) in (list, dict):
            found.append(v)
        if type(v) in (list, dict, tuple):
            boxes(v, found)
    return found


def changed(box, was):
    """What is new in it since ``was``, a copy; None: nothing."""
    if len(box) != len(was) or type(box) is dict and box.keys() != was.keys():
        return box, True
    new = {k: v for k, v in (box.items() if type(box) is dict else enumerate(box)) if v is not was[k]}
    return (new, False) if new else None


def change(box, new, all):
    if all and type(box) is dict:
        box.clear()
        box.update(new)
    elif all:
        box[:] = new
    else:
        for k, v in new.items():
            box[k] = v


def pack(o):
    """(bytes, arrays): fails here, before anything is sent, for what can't be sent."""
    arrays, f = [], io.BytesIO()
    _Pickler(f, arrays).dump(o)
    return f.getvalue(), arrays


class Wire:
    def __init__(self, sock):
        self.sock = sock
        self.out = self.into = None
        self.carried = 0  # bytes of arrays, both ways

    def send(self, packed, also=(), evaluate=mx.eval, note=lambda: None):
        """``also``: arrays to compute in the same go. ``note``: asked after that, for the other side's ``note``."""
        data, arrays = packed
        # small ones first, joined: reading each by itself out of the card's memory takes about 0.1 ms
        small = [i for i, a in enumerate(arrays) if a.nbytes <= 1 << 16]
        order = small + [i for i, a in enumerate(arrays) if a.nbytes > 1 << 16]
        flat = [mx.contiguous(arrays[i].reshape(-1)).view(mx.uint8) for i in order if arrays[i].size]
        n = sum(1 for i in small if arrays[i].size)
        if n > 1:
            flat[:n] = [mx.concatenate(flat[:n])]
        evaluate(flat, *also)
        spec, at = [None] * len(arrays), 0
        for i in order:
            spec[i] = _dtype(arrays[i].dtype), arrays[i].shape, at
            at += arrays[i].nbytes
        self.carried += at
        if at and (self.out is None or self.out.size < at):
            if self.out:
                self.out.close()
                self.out.unlink()
            self.out = _Memory(create=True, size=max(at, 1 << 24))
        o = 0
        for v in flat:
            np.frombuffer(self.out.buf, np.uint8, v.size, o)[:] = np.array(v, copy=False)
            o += v.size
        head = pickle.dumps((self.out.name if at else None, spec, len(data), note()))
        self.sock.sendall(struct.pack("<Q", len(head)) + head + data)

    def _read(self, n):
        b = bytearray(n)
        v = memoryview(b)
        while n:
            if not (k := self.sock.recv_into(v[-n:])):
                raise EOFError
            n -= k
        return b

    def recv(self):
        name, spec, n, self.note = pickle.loads(self._read(struct.unpack("<Q", self._read(8))[0]))
        data = self._read(n)
        if name and (self.into is None or self.into.name != name):
            if self.into:
                self.into.close()
            self.into = _Memory(name)
        arrays = []
        for d, shape, o in spec:
            t = getattr(mx, d)
            k = int(np.prod(shape, dtype=np.int64)) * t.size
            if k:
                a = mx.array(np.frombuffer(self.into.buf, np.uint8, k, o)).view(t).reshape(shape)
            else:
                a = mx.zeros(shape, t)
            arrays.append(a)
            self.carried += k
        if self.into and self.into.size > 1 << 26:  # read, and it would stay as long as this program has it open
            self.into.close()
            self.into = None
        return _Unpickler(io.BytesIO(bytes(data)), arrays).load()

    def trim(self):
        """Gives the memory of a big message back (the layers' weights)."""
        if self.out and self.out.size > 1 << 26:
            self.out.close()
            self.out.unlink()
            self.out = None

    def close(self):
        for m in (self.out, self.into):
            if m:
                m.close()
        if self.out:
            self.out.unlink()
        self.out = self.into = None
        self.sock.close()
