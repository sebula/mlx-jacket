"""An NVIDIA card for the official MLX, which stays as it is.

After ``import mlx_jacket`` a model that is loaded gives the card as many of its layers as fit there; the rest runs on
the Mac's GPU as before. The card's layers run in a second program, with MLX for CUDA, which starts and ends by itself.
``python -m mlx_jacket script.py`` (or ``-m module``) does the same for a program that doesn't import it.

``MLX_CARD_LAYERS``: how many layers at most, 0 for none. ``MLX_CARD_RESERVE``: GB of the card's memory kept for the work
itself (by default a fifth of it, at least 1 and at most 2). If the work needs more, the Mac takes layers back.
"""

import atexit
import collections
import copyreg
import functools
import gc
import inspect
import os
import socket
import subprocess
import sys
import threading
import time
import types
import warnings
import weakref

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from . import experts, wire

sys.modules["mlx_jacket_wire"] = wire
sys.modules["mlx_jacket_experts"] = experts
experts.Experts.__module__ = "mlx_jacket_experts"


class Prev:
    def __init__(self, part=None):
        self.part = part


class State:
    def __init__(self, key, cls, attrs, gone, want=()):
        self.key, self.cls, self.attrs, self.gone, self.want = key, cls, attrs, gone, want


wire.Prev, wire.State = Prev, State
Prev.__module__ = State.__module__ = "mlx_jacket_wire"

VERSION = "0.1.2"
RUNTIME = "/Library/Application Support/Jacket/runtime"  # a link that Jacket makes
_here = os.path.dirname(os.path.abspath(__file__))
_lock = threading.RLock()


AGAIN = "The layers that were there are gone: load the model again."
LOST = "[mlx_jacket] The card's program has ended after an error. " + AGAIN


class _Traced(RuntimeError):
    """Inside mx.compile or mx.vmap: there are no numbers yet that could go to the card."""


def _why(e):
    if not os.path.exists(RUNTIME + "/libjacket-forward.dylib"):
        return "Jacket isn't set up on this Mac: https://getjacket.app"
    if "There is no gpu 1" in str(e):
        return "Jacket has no card ready: see its window."
    return str(e)


class _Card:
    """The card's program."""

    def __init__(self, keys=0):
        ours, theirs = socket.socketpair()
        mlx = os.environ.get("MLX_JACKET_CARD", os.path.join(_here, "card"))  # the folder with MLX for CUDA
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([mlx] + [os.path.abspath(p) for p in sys.path if p])
        env.setdefault("MLX_ENABLE_TF32", "0")  # as exact as the Mac's GPU for 32-bit weights
        env.setdefault("MLX_GATED_DELTA_CHUNK", "1")  # the one in blocks of 16 is 5e-4 off, this one 3e-7
        cache = os.path.join(os.path.expanduser("~/Library/Caches/mlx-jacket"), VERSION)
        try:  # the headers are those of the CUDA version that Jacket has now
            with open(RUNTIME + "/root/usr/local/cuda/.jacket-cuda") as f:
                cuda = f.read().strip()
        except OSError:
            cuda = "other"
        env.setdefault("MLX_CUDA_HEADERS_DIR", os.path.join(cache, "headers-" + cuda))
        if "MLX_PTX_CACHE_DIR" not in env:  # kernels compiled at their first use: otherwise in the folder that macOS empties
            env["MLX_PTX_CACHE_DIR"] = os.path.join(cache, "kernels")
            os.makedirs(env["MLX_PTX_CACHE_DIR"], exist_ok=True)
            if not os.listdir(env["MLX_PTX_CACHE_DIR"]):
                print("[mlx_jacket] First use: the card's programs are compiled now and kept, so it's slow only this time.", file=sys.stderr)
        if os.path.exists(lib := os.path.join(os.path.dirname(mx.__file__), "lib", "mlx.metallib")):
            env.setdefault("MLX_METALLIB", lib)  # it wants the Mac's kernels to start, though it uses none
        self.process = subprocess.Popen(
            [sys.executable, "-P", os.path.join(_here, "worker.py"), str(theirs.fileno())],
            pass_fds=[theirs.fileno()], env=env, stdin=subprocess.DEVNULL,
        )
        theirs.close()
        self.wire = wire.Wire(ours)
        self.keys = keys
        self.ended = False
        self.layers, self.whole = {}, []  # weak references, those of layers by key
        self.drop = []  # what the Mac's side no longer has
        self.paths = {}  # packages with folders of their own, see _tell_paths
        self.told, self.given = set(), set()  # classes that _tell looked at, and what it sent
        atexit.register(self.close)

    def close(self):
        self.wire.close()
        try:
            self.process.wait(5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def key(self, owner=None):
        self.keys += 1
        if owner is not None:
            self.owned(owner, self.keys)
        return self.keys

    def owned(self, owner, key):
        weakref.finalize(owner, self.drop.append, key).atexit = False

    def __call__(self, what, *args):
        with _lock:
            if self.ended:
                raise RuntimeError(LOST)
            if self.drop and what != "drop":
                keys, self.drop[:] = list(self.drop), []
                self("drop", keys)
            packed = wire.pack((what, args))
            try:
                mx.eval(packed[1])
            except (ValueError, RuntimeError) as e:
                raise _Traced(f"[mlx_jacket] Layers on the card can't be inside mx.compile or mx.vmap. {e}") from None
            try:
                self.wire.send(packed)
                ok, answer = self.wire.recv()
            except (EOFError, BrokenPipeError, ConnectionResetError):
                self.ended = True
                raise RuntimeError(f"[mlx_jacket] The card's program ended ({self.process.wait()}). {AGAIN}") from None
            if ok is None:  # it can't go on
                self.ended = True
                self.close()
                raise RuntimeError(f"[mlx_jacket] On the card:\n{answer}{AGAIN}")
        if not ok:
            raise RuntimeError("[mlx_jacket] On the card:\n" + answer)
        return answer

_card = None
_queue = []  # calls of layers that follow each other, given to the card together
_last = None  # (layer, its results), to see whether the next layer takes just those


class _Result:
    """What a layer on the card gives to the next layer there, without coming to the Mac in between: an array or several. If
    something else takes it after all, it comes, and from then on that layer's results always do."""

    def __init__(self, layer):
        self._layer, self._value = layer, None

    def _get(self):
        with _lock:
            if self._value is None:
                if _pending is not self:
                    if _before and _before() is self:
                        self._layer["next"] = self._layer["alone"] = False
                        self._value = _card("before")
                        return self._value
                    raise RuntimeError("[mlx_jacket] A result inside the card's layers is no longer there.")
                self._layer["next"] = self._layer["alone"] = False
                self._value = _run()
            return self._value


class _Pending:
    """An array of such a result."""

    def __init__(self, result, part):
        self._result, self._part = result, part

    def _get(self):
        v = self._result._get()
        return v if self._part is None else v[self._part]

    @property
    def __mlx_array__(self):  # as mx.add and the like read it; others raise a TypeError
        return self._get()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._get(), name)


def _refs(ref):
    b = ref()
    return sys.getrefcount(b)


def _refs_alone():
    """What _refs gives when only its caller has the object: Python 3.14 counts otherwise than 3.13."""
    b = _Result(None)
    return _refs(weakref.ref(b))


_refs_alone = _refs_alone()


def _forward(name):
    def f(self, *args):
        return getattr(self._get(), name)(*(a._get() if isinstance(a, _Pending) else a for a in args))

    return f


for _n in ("add radd sub rsub mul rmul truediv rtruediv floordiv rfloordiv mod rmod pow rpow matmul rmatmul neg abs getitem "
           "setitem len iter eq ne lt le gt ge bool float int and or invert iadd isub imul").split():
    setattr(_Pending, f"__{_n}__", _forward(f"__{_n}__"))
_Pending.__hash__ = object.__hash__
_pending = None  # the last call's _Result, of the calls in _queue
_before = None  # the one that the last call given to the card took: the model's variable may still have it


# State: an object given to a layer on the card (a cache). It stays there; here are its small parts, the others on demand.
# mlx-lm's own caches also stay there when chats join, end or are copied: those methods run there, in the next trip.
_states = {}
_ops = []  # (new object's key or None, state, method, arguments), and the objects: not done yet


def _flush():
    with _lock:
        if _ops:
            ops, used = _taken()
            try:
                back = _card("ops", ops)
            except BaseException:
                _look(used)
                raise
            for k, (near, names) in back.items():
                _state_back(used[k], near, names)


def _taken():
    ops, used = [o for o, _ in _ops], {}
    for _, u in _ops:
        used.update(u)
    _ops.clear()
    return ops, used


def _look(used):
    """After an error: what the card has now."""
    if _card.ended:
        return
    late = {k: o for k, o in used.items() if o.__dict__["_jacket"].get("late")}
    for k, (near, names) in (_card("look", list(late)) if late else {}).items():
        _state_back(late[k], near, names)


def _weak(v):
    """Weak references, also in a list or the like: what they lead to is the Mac's, so they stay here."""
    return isinstance(v, weakref.ReferenceType) or isinstance(v, (list, tuple, set, dict)) and \
        any(map(_weak, v.values() if isinstance(v, dict) else v))


def _only_weak(d):
    return {k: v for k, v in d.items() if _weak(v)}


def _later(o, used):
    """The object's parts are known after the next trip only."""
    for x in used.values():
        far, weak = x.__dict__["_jacket"], _only_weak(x.__dict__)
        x.__dict__.clear()
        x.__dict__.update(weak)
        x.__dict__["_jacket"] = dict(key=far["key"], far=set(), got={}, names=set(), late=True, want=far.get("want", set()))


def _made(cls, key):
    o = cls._jacket_class.__new__(cls._jacket_class)
    o.__class__ = cls
    o.__dict__.clear()
    _card.owned(o, key)
    o.__dict__["_jacket"] = dict(key=key, far=set(), got={}, names=set(), late=True)
    return o


def _cache_methods(cls):
    def later(name):  # these give nothing back
        def f(self, *args, **kwargs):
            with _lock:
                used = {}
                _ops.append(((None, _out(self, used), name, _out(args, used), _out(kwargs, used)), used))
                _later(self, used)

        return f

    kinds = {}  # what these methods make, once seen

    def new(first, name, *args):
        with _lock:
            if name in kinds:
                used, key = {}, _card.key()
                _ops.append(((key, _out(first, used), name, _out(args, used), kinds[name]), used))
                _later(first, used)
                o = used[key] = _made(_state_class(kinds[name]), key)
                return o
            _flush()
            used, key = {}, _card.key()
            made, back = _card("new", key, _out(first, used), name, _out(args, used))
            for k, (near, names) in back.items():
                _state_back(used[k], near, names)
            o = _made(_state_class(made[0]), key)
            _state_back(o, *made[1:])
            kinds[name] = made[0]
            return o

    def __deepcopy__(self, memo):
        with _lock:
            used, key = {}, _card.key()
            state = _out(self, used)
            o = memo[id(self)] = _made(type(self), key)
            _ops.append(((key, state, None, (), type(self)._jacket_class), {**used, key: o}))
            return o

    def state(self):
        if sys._getframe(1).f_globals.get("__name__") == "mlx_lm.generate":
            return ()  # it only wants them computed, and that they are
        return cls.state.fget(self)

    def nbytes(self):
        _flush()
        return _card("nbytes", self.__dict__["_jacket"]["key"]) if self.__dict__["_jacket"]["far"] else cls.nbytes.fget(self)

    d = dict(__deepcopy__=__deepcopy__, state=property(state, cls.state.fset), nbytes=property(nbytes))
    d.update((n, later(n)) for n in ("filter", "extend", "finalize") if hasattr(cls, n))
    if hasattr(cls, "extract"):
        d["extract"] = lambda self, idx: new(self, "extract", idx)
    if hasattr(cls, "merge"):
        d["merge"] = classmethod(lambda _, caches: new(caches[0], "merge", list(caches)))
    return d



def _seen(a):
    """What to compare with later: is it still what the card has? (a list may be changed in place)"""
    return [a, *a] if isinstance(a, (list, tuple)) else [a]


def _same(a, seen):
    now = _seen(a)
    return seen is not None and len(now) == len(seen) and all(x is y for x, y in zip(now, seen))


def _state_class(cls):
    if cls not in _states:

        def __getattr__(self, name):
            far = self.__dict__.get("_jacket")
            if far and far.get("late") and not name.startswith("__"):
                _flush()
                if far.get("late"):  # only then is it still
                    raise RuntimeError(LOST)
                return getattr(self, name)
            if far and name in far["far"]:
                a = self.__dict__[name] = _card("fetch", far["key"], name)
                far["got"][name] = _seen(a)
                far.setdefault("want", set()).add(name)  # if it is small, from now on it comes along by itself
                return a
            if hasattr(cls, "__getattr__"):
                return cls.__getattr__(self, name)
            raise AttributeError(f"{cls.__name__!r} object has no attribute {name!r}")

        def __reduce_ex__(self, protocol):  # copies are whole and of the original class
            _flush()
            far = self.__dict__["_jacket"]
            d = {n: getattr(self, n) for n in far["far"]}
            d.update((k, v) for k, v in self.__dict__.items() if k != "_jacket")
            return copyreg.__newobj__, (cls,), d

        def __setattr__(self, name, value):
            if self.__dict__["_jacket"].get("late"):
                _flush()
            super(_states[cls], self).__setattr__(name, value)

        # type(cache)(...) and type(cache).__new__(...) in a program: a new one is the Mac's, of the original class
        made = type(type(cls).__name__, (type(cls),), {"__call__": lambda _, *a, **k: cls(*a, **k)})

        def __new__(_, *args, **kwargs):
            return cls.__new__(cls, *args, **kwargs)

        own = _cache_methods(cls) if cls.__module__ == "mlx_lm.models.cache" and cls.__name__ != "CacheList" else {}
        _states[cls] = made(cls.__name__, (cls,), dict(
            own, __new__=__new__, __getattr__=__getattr__, __setattr__=__setattr__, __reduce_ex__=__reduce_ex__, __module__=cls.__module__,
            __qualname__=cls.__qualname__, _jacket_class=cls))
    return _states[cls]


def _others(cls):
    """(class, name, method) of what a program put on a cache's class from a module of its own."""
    found = []
    for c in cls.__mro__:
        for k, v in list(vars(c).items()):
            for f in (v.fget, v.fset) if isinstance(v, property) else (getattr(v, "__func__", v),):
                n = f.__module__ if isinstance(f, types.FunctionType) else None
                if n not in (None, "__main__", c.__module__) and n.split(".")[0] not in ("mlx", "mlx_jacket") and n in sys.modules:
                    found.append((c, k, v))
                    break
    return found


def _tell(cls):
    """The card's program has the class as its maker wrote it. It needs the methods that a program changed, too."""
    if cls in _card.told:
        return
    _card.told.add(cls)
    for m in _others(cls):
        if m[:2] not in _card.given:
            _card.given.add(m[:2])
            wire.own.methods = True
            try:
                _card("also", [m])
            except Exception as e:  # it does without
                warnings.warn(f"[mlx_jacket] {cls.__name__}.{m[1]} is the original on the card. {e}")
            finally:
                wire.own.methods = False


def _send_state(o, used):
    d = o.__dict__
    far = d.get("_jacket")
    if far is None:
        _tell(type(o))
        attrs = {k: v for k, v in d.items() if not _weak(v)}
        s = State(_card.key(o), type(o), attrs, [])
        wire.pack(s)  # not for the card if this fails: nothing is changed yet
        o.__class__ = _state_class(type(o))
        far = d["_jacket"] = dict(key=s.key, far=set(), got={}, names=set(attrs))
    elif far.get("late"):
        s = State(far["key"], o._jacket_class, {}, [], far.get("want", ()))
    else:
        attrs = {k: v for k, v in d.items() if k != "_jacket" and not _same(v, far["got"].get(k)) and not _weak(v)}
        s = State(far["key"], o._jacket_class, attrs, [k for k in far["names"] if k not in d and k not in far["far"]], far.get("want", ()))
    used[far["key"]] = o
    return s


def _state_back(o, near, names):
    d = o.__dict__
    far, weak = d["_jacket"], _only_weak(d)
    d.clear()
    d.update(weak)
    d.update(near)
    d["_jacket"] = far
    far.update(far=set(names), got={}, names=set(near) | set(names), late=False)


def _out(o, used):
    if isinstance(o, _Pending):
        return Prev(o._part) if o._result is _pending else o._get()
    if isinstance(o, (list, tuple)):
        return type(o)(_out(v, used) for v in o)
    if type(o) is dict:
        return {k: _out(v, used) for k, v in o.items()}
    if isinstance(o, (mx.array, mx.Dtype, str, int, float, bool, type(None), nn.Module)) or not hasattr(o, "__dict__"):
        return o
    return _send_state(o, used)


def _run():
    global _pending, _before
    if _before and (b := _before()) is not None and b._value is None and _refs(_before) > _refs_alone:
        b._get()
    asked = [(i, p) for i, c in enumerate(_queue) if c[3] and (p := c[3]()) is not None and i < len(_queue) - 1]
    kept = [(i, p) for i, p in asked if i != len(_queue) - 2]
    _before = weakref.ref(asked[-1][1]) if asked and asked[-1][0] == len(_queue) - 2 else None
    del asked
    _pending = None
    calls, used = [c[0] for c in _queue], {}
    for c in _queue:
        used.update(c[1])
    first, boxes = _queue[0][2], [c[4] for c in _queue]
    _queue.clear()
    ops, more = _taken()
    used.update(more)
    try:
        out, back, between, news = _card("run", calls, [i for i, _ in kept], ops)
        less = _card.wire.note  # layers that come back
    except BaseException:
        _look(used)
        raise
    for (_, p), v in zip(kept, between):
        p._value, p._layer["next"], p._layer["alone"] = v, False, False
    for k, (near, names) in back.items():
        _state_back(used[k], near, names)
    for i, j, *new in news:
        wire.change(boxes[i][j], *new)
    if less:
        _less(less)
    if _several(out):
        return type(out)(_no_grad(first, a) for a in out)
    return _no_grad(first, out) if isinstance(out, mx.array) else out


def _lighter(module):
    """It gives tables with every result that can't stay on the card, and most of its time goes into carrying them: the Mac's
    GPU is faster with it, if it has the room."""
    there = [m.__dict__["_jacket"] for m in module.modules() if on_card(m) and "whole" not in m.__dict__["_jacket"]]
    if mx.get_active_memory() + 2 * sum(j["bytes"] for j in there) < mx.device_info(mx.Device(mx.gpu))["max_recommended_working_set_size"]:
        _less([j["key"] for j in there])


def _less(keys):
    """The card's memory was not enough for its layers and their work: these come back to the Mac's GPU."""
    global _placed
    _placed += 1
    back = [m for k in keys if (r := _card.layers.pop(k, None)) and (m := r()) is not None and on_card(m)]
    ids = {id(m) for m in back}
    for r in list(_card.whole):
        if (m := r()) is None or not on_card(m):
            _card.whole.remove(r)
        elif any(id(x) in ids for x in m.modules()):
            _card.whole.remove(r)
            _back(m)
    for m in back:
        _back(m)
    for r in _card.layers.values():
        if (m := r()) is not None and on_card(m):
            m.__dict__["_jacket"]["next"] = False  # another layer may follow now
    _card("look", [])  # it lets go of what brought the last one here
    _card.wire.trim()


def _several(out):
    return type(out) in (tuple, list) and len(out) > 0 and all(isinstance(a, mx.array) for a in out)


def _taken_alone(args, kwargs, outs):
    """Whether a call takes all of ``outs`` and nobody else has them: only the loop's variables, the call and ``_last``.
    None: it takes something else. Arrays are never in a variable here, that would count."""
    counts, parts, boxes = [], [], {}  # first all counts: what _on_the_way looks at is a holder too, before Python 3.13
    for j in range(len(outs)):
        k = next((k for k in range(len(args)) if args[k] is outs[j]), None)
        if k is not None:
            counts.append((sys.getrefcount(args[k]), _held[bool(kwargs)], j))
        elif (k := next((k for k in kwargs if kwargs[k] is outs[j]), None)) is not None:
            counts.append((sys.getrefcount(kwargs[k]), _held[2], j))
        elif (k := _carrier(args, kwargs, outs[j])) is not None:
            # in a tuple or the like, as the rest of a result is passed on: nobody else may have the part, nor the tuple
            parts.append((sys.getrefcount(outs[j]), j))
            boxes[k] = (sys.getrefcount(args[k]), _held[bool(kwargs)]) if isinstance(k, int) else (sys.getrefcount(kwargs[k]), _held[2])
        else:
            return None
    if any(n > _inside and n > _inside + _on_the_way(outs, j, 0) for n, j in parts):
        return False
    for k, (n, most) in boxes.items():  # _last doesn't have it: one less than an array
        if not most or n > most - 1 + _on_the_way([args[k] if isinstance(k, int) else kwargs[k]], 0):
            return False
    return all(n <= most or most and n <= most + _on_the_way(outs, j) for n, most, j in counts)


_inside = sys.getrefcount([mx.zeros(1)][0]) + 2  # an array in _last, in the tuple it is passed on in, and looked at


def _carrier(args, kwargs, a):
    """Which argument is a list, tuple or dict with ``a`` in it."""
    return next((k for k, v in (*enumerate(args), *kwargs.items()) if isinstance(v, (list, tuple, dict)) and
                 any(x is a for x in (v.values() if isinstance(v, dict) else v))), None)


def _pendings(args):
    """The results in a call's arguments that haven't come to the Mac."""
    for a in args:
        if isinstance(a, _Pending):
            yield a
        elif isinstance(a, (list, tuple)):
            yield from _pendings(a)
        elif type(a) is dict:
            yield from _pendings(a.values())


def _on_the_way(outs, j, loop=1):
    """How many functions between the model's loop and the layer have it as an argument. That ends when they return."""
    n, f = 0, sys._getframe(1)
    while f:
        c = f.f_code
        if c.co_filename != __file__:
            there = f.f_locals
            named = c.co_argcount + c.co_kwonlyargcount
            packed = c.co_varnames[named:named + bool(c.co_flags & 4) + bool(c.co_flags & 8)]
            n += sum(1 for k in there if there[k] is outs[j])
            for k in packed:
                v = there.get(k, ())
                n += sum(1 for u in (v if isinstance(v, tuple) else list(v)) if (u if isinstance(v, tuple) else v[u]) is outs[j])
        f = f.f_back
    return max(0, n - loop)  # the loop's own variable is in _held


def _no_grad(x, out):
    """``out``, with an error instead of a silent zero when a gradient is asked of it."""
    if not isinstance(x, mx.array):
        return out

    @mx.custom_function
    def f(x):
        return out

    @f.vjp
    def f(*_):
        raise RuntimeError("[mlx_jacket] No training through layers on the card: mlx_jacket.recall(model) first.")

    return f(x)


_classes = {}
LONG = 1 << 19  # numbers in a result
CABLE = 7e8  # bytes a second to the card and back, all copies included: measured with 16 to 200 MB a call


def _layer_class(cls):
    if cls not in _classes:

        def __call__(self, *args, **kwargs):
            global _last, _pending
            with _lock:
                me = self.__dict__["_jacket"]
                _there(me)
                if (same := me.get("whole")) and not all(_parts(m) == p for m, p in same):
                    _apart(self)  # a layer was replaced, a setting changed: the model's own code runs here again
                    return self(*args, **kwargs)
                x = args[0] if same and args else None  # not for a layer: _held counts who has its input
                if isinstance(x, mx.array) and x.ndim > 1 and x.shape[-1] > 1 and mx.issubdtype(x.dtype, mx.integer) and x.size * me["each"] > LONG:
                    # a long prompt: its scores are big and mostly not looked at. Made here they are computed only if they are
                    return cls.__call__(self, *args, **kwargs)
                at = None if args else next((k for k, a in kwargs.items() if isinstance(a, (mx.array, _Pending))), None)
                follows = _pending is not None and any(a._result is _pending for a in _pendings((*args, *kwargs.values())))
                if _queue and not follows:
                    _pending._get()
                args = tuple(a._get() if isinstance(a, _Pending) and a._result is not _pending else a for a in args)
                kwargs = {k: a._get() if isinstance(a, _Pending) and a._result is not _pending else a for k, a in kwargs.items()}
                if _last and (alone := _taken_alone(args, kwargs, _last[1])) is not None:
                    _last[0]["next"] = _last[0]["alone"] and alone
                _last = None
                used = {}
                try:
                    _queue.append(((me["key"], _out(args, used), _out(kwargs, used)), used, None if _queue else args[0] if args else kwargs.get(at), None, wire.boxes([*args, *kwargs.values()], [])))
                    if me["next"]:
                        _pending = _Result(me)
                        _queue[-1] = _queue[-1][:3] + (weakref.ref(_pending), _queue[-1][4])
                        kind = me.get("gives")
                        return kind[0](_Pending(_pending, i) for i in range(kind[1])) if kind else _Pending(_pending, None)
                    t, carried = time.perf_counter(), _card.wire.carried
                    out = _run()
                    t, carried = time.perf_counter() - t, _card.wire.carried - carried
                except BaseException:
                    _queue.clear()
                    _pending = None
                    raise
                if not same:
                    if isinstance(out, mx.array):
                        _last, me["gives"] = (me, (out,)), None
                    elif _several(out):
                        _last, me["gives"] = (me, tuple(out)), (type(out), len(out))
                elif isinstance(out, mx.array) and isinstance(x, mx.array) and x.size:
                    me["each"] = out.size / x.size
                if me.get("auto") and not isinstance(out, mx.array) and not _several(out):
                    me["heavy"] = me.get("heavy", 0) + 1 if carried / CABLE > t / 2 else 0
                    if me["heavy"] > 2:
                        me["heavy"] = 0
                        _lighter(self)
                return out

        _classes[cls] = type(cls.__name__, (cls,), dict(
            __call__=__call__, __module__=cls.__module__, __qualname__=cls.__qualname__, _jacket_class=cls))
    return _classes[cls]


def _count(named):
    """The references to a layer's result that only the model's loop has, counted where ``__call__`` above counts. They
    depend on whether the call has named arguments (1), or no others (2)."""
    seen = []

    class Layer:
        def __call__(self, *args, **kwargs):
            global _last
            with _lock:
                at = None if args else next((k for k, a in kwargs.items() if isinstance(a, (mx.array, _Pending))), None)
                args = tuple(a._get() if isinstance(a, _Pending) and a._result is not _pending else a for a in args)
                kwargs = {k: a._get() if isinstance(a, _Pending) and a._result is not _pending else a for k, a in kwargs.items()}
                if _last and args and args[0] is _last[1][0]:
                    seen.append(sys.getrefcount(args[0]))
                elif _last and at and kwargs[at] is _last[1][0]:
                    seen.append(sys.getrefcount(kwargs[at]))
                _last = None
                out = mx.zeros(1)
                _last = {}, (out,)
                return out

    def model(x, keep):
        h = []
        for layer in [Layer() for _ in range(3)]:
            x = layer(x=x, cache=None) if named == 2 else layer(x, cache=None) if named else layer(x)
            if keep:
                h.append(x)
        return x

    global _last
    model(mx.zeros(1), False)
    model(mx.zeros(1), True)
    _last = None
    alone, kept = max(seen[:2]), min(seen[2:])
    return alone if alone < kept else 0  # 0: can't tell, so every result comes to the Mac


_held = _count(0), _count(1), _count(2)


def _there(jacket):
    if jacket["card"].ended:
        raise RuntimeError(LOST)


def on_card(module):
    """Whether this layer runs on the card."""
    return "_jacket" in module.__dict__


def _leaves(module):
    seen = set()
    for m in module.modules():
        if id(m) in seen:  # one module under two names
            continue
        seen.add(id(m))
        for k, v in list(m.items()):
            if isinstance(v, mx.array):
                yield m, k, v


_files = {}  # id of an array that mx.load made -> (weak reference to it, file, name)
_mx_load = mx.load
_loaded = 0  # bytes that mx.load gave and no model has taken


def _noted_load(file, *args, **kwargs):
    global _loaded
    out = _mx_load(file, *args, **kwargs)
    found = out[0] if isinstance(out, tuple) else out  # with return_metadata
    if isinstance(found, dict):
        _loaded += sum(v.nbytes for v in found.values() if isinstance(v, mx.array))
    if isinstance(found, dict) and isinstance(file, (str, os.PathLike)) and str(file).endswith(".safetensors"):
        for k, v in found.items():
            _files[id(v)] = weakref.ref(v, lambda _, i=id(v): _files.pop(i, None)), os.path.abspath(file), k
    return out


mx.load = _noted_load


def _unread(arrays, files):
    """Arrays that came from a file as they are go back to "not read yet": whoever still has them reads them again."""
    for v in arrays:
        ref, file, name = _files.get(id(v), (None, None, None))
        if ref is not None and ref() is v and os.path.exists(file):
            if file not in files:
                files[file] = _mx_load(file)
            fresh = files[file].pop(name)
            if fresh.shape == v.shape and fresh.dtype == v.dtype:
                v[...] = fresh


def _tell_paths():
    """Folders that a program added to packages of others while it runs, with its own versions of their modules: the card's
    program looks there as well."""
    new = {}
    for name, m in sorted(sys.modules.items()):
        path = getattr(m, "__path__", None)
        if not isinstance(path, list):
            continue
        above, _, last = name.rpartition(".")
        known = getattr(sys.modules.get(above), "__path__", ()) if above else sys.path
        if above in _card.paths or any(os.path.split(p)[0] not in known or os.path.basename(p) != last for p in path):
            if _card.paths.get(name) != path:
                new[name] = _card.paths[name] = list(path)
    if new:
        _card("paths", list(new.items()))  # a package before what is in it


def _put(module, files, others=(), auto=False):
    """``others``: ids of modules that layers share. They keep what they have, a layer that stays needs it."""
    _tell_paths()
    n = sum(v.nbytes for _, _, v in _leaves(module))
    _card("put", key := _card.key(module), module)
    _unread([v for _, _, v in _leaves(module)], files)
    for m, k, _ in list(_leaves(module)):
        if id(m) not in others:
            del m[k]
    object.__setattr__(module, "_jacket", dict(key=key, card=_card, next=False, alone=True, bytes=n, auto=auto))
    module.__class__ = _layer_class(type(module))
    _card.layers[key] = weakref.ref(module)


class _Same(list):
    """Equal if it holds the very same objects."""

    def __eq__(self, other):
        return len(self) == len(other) and all(a is b for a, b in zip(self, other))


def _parts(module):
    """What a module's own code works with: its parts and settings."""
    found = _Same()

    def look(v):
        found.append(v)
        for u in v.values() if isinstance(v, dict) and not isinstance(v, nn.Module) else v if isinstance(v, (list, tuple)) else ():
            look(u)

    for v in module.values():
        look(v)
    for k, v in module.__dict__.items():
        if k not in ("_jacket", "_training", "_no_grad"):
            look(v)
    return found


def _children(module):
    found = []

    def look(v):
        if isinstance(v, nn.Module):
            found.append(v)
        elif isinstance(v, (dict, list, tuple)):
            for u in v.values() if isinstance(v, dict) else v:
                look(u)

    for v in module.values():
        look(v)
    return found


def _together(model, room, files, auto=False):
    """Every layer is on the card. The model is one call there if the rest fits too: word table, norms, scores. The Mac keeps
    its own of those, for long prompts."""
    rest = [v for _, _, v in _leaves(model)]
    if sum(v.nbytes for v in {id(v): v for v in rest}.values()) > room:
        return
    order, seen = [], set()

    def look(m):
        if id(m) in seen or on_card(m):
            return
        seen.add(id(m))
        for x in _children(m):
            look(x)
        if callable(getattr(type(m), "__call__", None)) and any(on_card(x) for x in m.modules()):
            order.append(m)  # after what is in it

    look(model)
    try:
        for m in order:
            inside = [x for x in m.modules() if x is not m]
            parts = [(x, _parts(x)) for x in [m, *(x for x in inside if not on_card(x) or "whole" in x.__dict__["_jacket"])]]
            key = _card.key(m)
            _card("whole", key, m, [x.__dict__["_jacket"]["key"] for x in inside if on_card(x) and "whole" not in x.__dict__["_jacket"]])
            object.__setattr__(m, "_jacket", dict(key=key, card=_card, next=False, alone=False, whole=parts, each=1e5, auto=auto))
            m.__class__ = _layer_class(type(m))
            _card.whole.append(weakref.ref(m))
        _unread(rest, files)
    except Exception:  # a part that can't be sent: as before, only the layers
        _apart(model)


def _apart(model):
    for m in model.modules():
        if on_card(m) and "whole" in m.__dict__["_jacket"]:
            _back(m)


def _back(m):
    if on_card(m):
        _there(m.__dict__["_jacket"])
        j = m.__dict__.pop("_jacket")
        m.__class__ = m._jacket_class
        if "whole" in j:
            _card("drop", [j["key"]])
        else:
            back = _card("take", j["key"])
            m.clear()
            dict.update(m, back)


def recall(model):
    """Everything back to the Mac's GPU."""
    global _placed
    _placed += 1
    for m in model.modules():
        if "_jacket_waits" in type(m).__dict__:
            m.__class__ = m._jacket_waits
    _apart(model)
    for m in model.modules():
        _back(m)


_placed = 0  # changes when a model's place does


def _layers(module):
    found = []

    def look(value):
        for v in list(value.values() if isinstance(value, dict) else value):
            if isinstance(v, (list, tuple)):
                if len(v) > 3 and all(isinstance(m, nn.Module) for m in v):
                    found.append((v, sum(a.nbytes for m in v for _, a in tree_flatten(m.parameters()))))
                else:
                    look(v)
            elif isinstance(v, dict):
                look(v)

    look(module)
    return sorted(found, key=lambda x: -x[1])


def _ready():
    """What the card has now. Starts its program if need be."""
    global _card
    if _card is None or _card.ended:
        _card = _Card(_card.keys if _card else 0)  # new keys: what the old one had isn't taken for what this one has
    gc.collect()  # a model that nobody has any more still has its layers there until Python looks for such things
    return _card("info")


def _room(info):
    r = os.environ.get("MLX_CARD_RESERVE")
    return info["free_memory"] - (float(r) * 2**30 if r else min(max(info["total_memory"] / 5, 2**30), 2 * 2**30))


def room():
    """Bytes of a model's layers that the card can take now; 0 without a card. For programs that check first whether a
    model fits in the Mac's memory."""
    if os.environ.get("MLX_CARD_LAYERS") == "0":
        return 0
    with _lock:
        try:
            return max(0, int(_room(_ready())))
        except (RuntimeError, OSError):
            return 0


def run_there(f):
    """Run a function without arguments in the card's program as well: for a program that changes, in modules of others, how
    layers work. It is sent by its name, and its module is loaded there."""
    with _lock:
        _ready()
        _tell_paths()
        _card("run_here", f)


def place(model, layers=None):
    """Give the card as many of the model's layers as fit. Returns how many it has and how many there are."""
    global _placed
    if layers is None and (e := os.environ.get("MLX_CARD_LAYERS")):
        layers = int(e)
    recall(model)
    _placed += 1
    lists = _layers(model)
    total = sum(len(l) for l, _ in lists)
    if layers == 0 or not total:
        return 0, total
    try:
        info = _ready()
    except (RuntimeError, OSError) as e:
        warnings.warn(f"[mlx_jacket] No NVIDIA card, the model stays on the Mac's GPU. {_why(e)}")
        return 0, total
    room = _room(info)
    files, stay = {}, 0
    runs, size = [[]], {}  # the layers there, in rows: each row is a trip, every time the model runs
    count = lambda: sum(map(len, runs))

    def better(n, left):
        """The card is full and a layer of n bytes comes next: a shorter row before gives its place to the one that goes on."""
        nonlocal room
        row = min(runs, key=len)
        if not 0 < len(row) < len(runs[-1]) or left < len(row) or n > room + sum(size[id(m)] for m in row):
            return False
        for m in row:
            _back(m)
            room += size[id(m)]
        runs.remove(row)
        return True

    seen = collections.Counter(id(m) for m in model.modules())
    try:
        for l, _ in lists:
            for i, m in enumerate(l):
                n = size[id(m)] = sum(a.nbytes for _, a in tree_flatten(m.parameters()))
                if (n > room or (layers is not None and count() >= layers)) and not better(n, len(l) - i):
                    return count(), total
                try:
                    here = collections.Counter(id(c) for c in m.modules())
                    _put(m, files, {i for i, n_here in here.items() if seen[i] > n_here}, layers is None)
                except Exception as e:  # such a layer can't be sent, one with an open file for example: it stays
                    if not stay:
                        warnings.warn(f"[mlx_jacket] {type(m).__name__} stays on the Mac's GPU. {e}")
                    stay += 1
                    if stay > 3 and not count():  # they are all like that
                        return 0, total
                    if runs[-1]:
                        runs.append([])
                    continue
                mx.clear_cache()
                room -= n
                runs[-1].append(m)
            if runs[-1]:
                runs.append([])
        _together(model, room, files, layers is None)
        return count(), total
    finally:
        _card.wire.trim()


def stream(model, share=0.5, layers=None):
    """For a mixture-of-experts model that is larger than the memory: the card gets whole layers,
    as many as fit, and the Mac keeps this share of the experts of each of the others and reads the rest from the model's files
    on the disk as they are needed (experts.py). On a card without room for one whole layer, its layers do that too. To load
    such a model without reading all of it: ``mlx_lm.load(path, lazy=True)`` with ``MLX_CARD_LAYERS=0``, then this.
    ``layers``: how many go to the card at most; by default as many as fit, whatever that variable says.
    Returns how many layers read from the disk now."""
    layers = sys.maxsize if layers is None else layers
    there = place(model, layers)[0]
    done = experts.stream(model, share, _files)
    if done and not there:
        place(model, layers)
    return done


_load, _update = nn.Module.load_weights, nn.Module.update
_loading = threading.local()


def _taken_up(n):
    """These many bytes became a model's weights."""
    global _loaded
    _loaded = max(0, _loaded - n)


def _load_weights(self, *args, _jacket_load=_load, **kwargs):
    if getattr(_loading, "on", False):  # part of a larger one
        return _jacket_load(self, *args, **kwargs)
    recall(self)
    _loading.on = True
    try:
        out = _jacket_load(self, *args, **kwargs)
    finally:
        _loading.on = False
    _taken_up(sum(v.nbytes for _, _, v in _leaves(self)))
    place(self)
    return out


nn.Module.load_weights = _load_weights


def _own_load(cls):
    """A model with a load_weights of its own may go on with its layers after MLX's: they get their place after all of it."""
    f = cls.__dict__.get("load_weights")
    if inspect.isfunction(f) and f is not _load_weights and not hasattr(f, "_jacket_own"):
        @functools.wraps(f)
        def load_weights(self, *args, **kwargs):
            return _load_weights(self, *args, _jacket_load=f, **kwargs)
        load_weights._jacket_own = True
        cls.load_weights = load_weights


def _new_class(cls, **kwargs):
    super(nn.Module, cls).__init_subclass__(**kwargs)
    _own_load(cls)


def _known(cls):
    for c in cls.__subclasses__():
        _own_load(c)
        _known(c)


assert "__init_subclass__" not in nn.Module.__dict__
nn.Module.__init_subclass__ = classmethod(_new_class)
_known(nn.Module)


def _update_weights(self, parameters, *args, **kwargs):
    """Some programs put a file's weights into a model with ``update``, and may still change the model after that. Such a
    model gets its place at its first call. ``update`` is also how training changes weights: only what fills most of a
    model, after as much was read from files, counts."""
    if not _loaded or getattr(_loading, "on", False):
        return _update(self, parameters, *args, **kwargs)
    n = sum(v.nbytes for _, v in tree_flatten(parameters) if isinstance(v, mx.array))
    if 2 * _loaded < n or not _layers(self):
        return _update(self, parameters, *args, **kwargs)
    recall(self)
    out = _update(self, parameters, *args, **kwargs)
    if 2 * n >= sum(v.nbytes for _, _, v in _leaves(self)):
        _taken_up(n)
        _wait(self)
    return out


nn.Module.update = _update_weights


_train = nn.Module.train


def _modes(module):
    return [m.training for m in module.modules()]


def _train_there(self, mode=True):
    """``train`` and ``eval``, for the layers on the card too: dropout, for one, asks for it at every call."""
    out = _train(self, mode)
    with _lock:
        if _card is not None and not _card.ended:
            there = [m for r in [*_card.layers.values(), *_card.whole] if (m := r()) is not None and on_card(m)]
            new = [(m, _modes(m)) for m in there]
            new = [(m, modes) for m, modes in new if m.__dict__["_jacket"].get("modes") != modes]
            if new:
                if _queue:
                    _pending._get()  # these were called before the change
                _card("modes", [(m.__dict__["_jacket"]["key"], modes) for m, modes in new])
                for m, modes in new:
                    m.__dict__["_jacket"]["modes"] = modes
    return out


nn.Module.train = _train_there


def _wait(model):
    cls = type(model)
    if not callable(getattr(cls, "__call__", None)):
        return

    def __call__(self, *args, **kwargs):
        try:
            mx.eval([v for _, v in tree_flatten((args, kwargs)) if isinstance(v, mx.array)])
        except (ValueError, RuntimeError) as e:  # inside mx.compile or mx.vmap
            if getattr(_loading, "compiles", 0):
                raise _Traced(str(e)) from None
            return cls.__call__(self, *args, **kwargs)
        self.__class__ = cls
        place(self)
        return self(*args, **kwargs)

    model.__class__ = type(cls.__name__, (cls,), dict(
        __call__=__call__, __module__=cls.__module__, __qualname__=cls.__qualname__, _jacket_waits=cls))


_mx_compile = mx.compile


def _compile(fun, inputs=None, outputs=None, shapeless=False):
    """mx.compile, for functions that may come to a layer on the card: those run as they are written. Not with ``inputs`` or
    ``outputs``: MLX has put its own things there by then."""
    compiled = _mx_compile(fun, inputs, outputs, shapeless)
    if inputs is not None or outputs is not None:
        return compiled
    plain = None

    @functools.wraps(fun)
    def f(*args, **kwargs):
        nonlocal plain
        if plain != _placed:
            _loading.compiles = getattr(_loading, "compiles", 0) + 1
            try:
                return compiled(*args, **kwargs)
            except _Traced:
                pass
            finally:
                _loading.compiles -= 1
            out = fun(*args, **kwargs)
            plain = _placed  # it may have been placed just now
            return out
        return fun(*args, **kwargs)

    f._jacket_compiled = "shapeless" if shapeless else True
    return f


mx.compile = _compile

_value_and_grad = nn.value_and_grad


def _whole_value_and_grad(model, fn):
    recall(model)  # training is on the Mac's GPU
    return _value_and_grad(model, fn)


nn.value_and_grad = nn.utils.value_and_grad = _whole_value_and_grad
