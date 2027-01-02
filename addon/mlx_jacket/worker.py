"""The card's program: MLX for CUDA, with the layers it was given and the state (caches) they work on."""

import collections
import copy
import gc
import importlib.util
import os
import socket
import sys
import time
import traceback
import weakref

import mlx.core as mx
import numpy as np

# Model code asks this before it takes a kernel written for Metal, often when it is loaded. This program works on the card.
mx.metal.is_available = lambda: False


class NoMetal(RuntimeError):
    pass


_metal_kernel = mx.fast.metal_kernel
metal = False  # a layer here can't do without


def metal_kernel(*args, **kwargs):
    """Says no when it is called, as MLX does where there is only CUDA: programs then take their other way. It would run on
    the Mac's GPU, in the middle of a layer: there and back for each of them."""
    kernel = _metal_kernel(*args, **kwargs)

    def call(*a, **k):
        if not metal:
            raise NoMetal("[metal_kernel] No Metal back-end.")
        return kernel(*a, **k)

    return call


mx.fast.metal_kernel = metal_kernel

s = importlib.util.spec_from_file_location("mlx_jacket_wire", os.path.join(os.path.dirname(__file__), "wire.py"))
wire = importlib.util.module_from_spec(s)
s.loader.exec_module(wire)

LONG = 1 << 19  # numbers a layer gives out, 256 tokens of 2048
SMALL = 1 << 16  # arrays up to this size are also kept on the Mac's side
modules, states = wire.modules, {}


class Prev:
    """In a call's arguments: the result of the call before, or a part of it."""

    def __init__(self, part=None):
        self.part = part


class State:
    """In a call's arguments: an object that stays here between calls."""

    def __init__(self, key, cls, attrs, gone, want=()):
        self.key, self.cls, self.attrs, self.gone, self.want = key, cls, attrs, gone, want


wire.Prev, wire.State = Prev, State
Prev.__module__ = State.__module__ = "mlx_jacket_wire"
sys.modules["mlx_jacket_wire"] = wire
s = importlib.util.spec_from_file_location("mlx_jacket_experts", os.path.join(os.path.dirname(__file__), "experts.py"))
sys.modules["mlx_jacket_experts"] = experts = importlib.util.module_from_spec(s)
s.loader.exec_module(experts)


def arrays(o, found, deep=True):
    if isinstance(o, mx.array):
        found.append(o)
    elif isinstance(o, dict):
        for v in o.values():
            arrays(v, found)
    elif isinstance(o, (list, tuple)):
        for v in o:
            arrays(v, found)
    elif hasattr(o, "__dict__") and not isinstance(o, type):
        arrays(vars(o), found)
    return found


times = collections.deque(maxlen=50)  # the last runs: building the graph, running it (s)
before = None  # what the last call took


tried = set()  # layers that have run here
wanted = {}  # key of a state -> names of parts that the Mac has asked for


def weak(v):
    """Whether it is, or has, a reference that doesn't keep its object: that means something only here."""
    if isinstance(v, (list, tuple, set, dict)):
        return any(map(weak, v.values() if isinstance(v, dict) else v))
    return isinstance(v, weakref.ReferenceType)


def stays(key, name, v):
    """Whether this part of a state stays here: arrays do, but for small ones that the Mac has asked for before."""
    if weak(v):
        return True
    many = isinstance(v, (list, tuple)) and any(isinstance(a, mx.array) for a in v) and all(a is None or isinstance(a, mx.array) for a in v)
    if not many and not isinstance(v, mx.array):
        return False
    return name not in wanted.get(key, ()) or sum(a.nbytes for a in (v if many else [v]) if a is not None) > SMALL


# The card can run out of memory: a picture's size or a chat's length is not known when the layers get their place. MLX works
# out later what it was asked for, and what an evaluation has done stays done if it fails: so a layer's weights go to the
# Mac's memory and the same evaluation goes on. After the trip the Mac takes as many layers back as were missing at once.
layers = {}  # key of each layer with weights here -> when it was last used
wholes = {}  # key of a model that is here whole -> keys of its layers
parked = {}  # key -> their weights in the Mac's memory
coming = {}  # the same for layers on their way back: MLX may not have read them yet
trip = []  # layers that this trip is for
missing = 0  # how many of those were in the Mac's memory at the same time
clock = 0


def leaves(m):
    """(where, name or index, array) of a module's weights. Not with a function in it that calls itself: such a one keeps
    what it has seen until Python's next cleaning."""
    found, todo = [], [m]
    while todo:
        o = todo.pop()
        for k, v in o.items() if isinstance(o, dict) else enumerate(o):
            if isinstance(v, mx.array):
                found.append((o, k, v))
            elif isinstance(v, (dict, list)):
                todo.append(v)
    return found


def full(e):
    return isinstance(e, RuntimeError) and "out of memory" in str(e)


def make_room(now=None):
    """Whether a layer went to the Mac's memory: first one that this trip doesn't need, the longest unused, then the trip's
    last. ``now``: the one that runs, whose turn it isn't. Without it the work is for several layers, and those that ran
    first don't have to wait for it."""
    global missing
    mx.synchronize()
    mx.clear_cache()
    idle = sorted(set(layers) - set(trip), key=layers.get)
    for k in [k for k in idle + (trip if now is None else trip[::-1]) if k != now and k in layers and k not in parked]:
        had, there, kept = mx.get_active_memory(), leaves(modules[k]), coming.pop(k, None)
        if kept is None:
            try:
                kept = [(o, name, np.array(mx.contiguous(a.reshape(-1)).view(mx.uint8)), a.dtype, a.shape) for o, name, a in there]
            except RuntimeError as e:
                if not full(e):
                    raise
                continue
        parked[k] = kept
        for o, name, *_ in kept:
            o[name] = None
        there = None
        mx.synchronize()  # it holds what its last work read
        mx.clear_cache()
        if mx.get_active_memory() < had:  # else work that is still to be done has them
            missing = max(missing, sum(1 for k in trip if parked.get(k)))
            return True
    return False


ROOM = 1 << 28
seen, limit = 0, 0  # when the card was last asked, and how much of its memory is for this program


def look_ahead():
    """Small work is queued for all layers at once, and then none of them can go: they need some room before it."""
    global seen, limit
    if time.monotonic() - seen > 1:
        limit = mx.device_info(mx.default_device())["free_memory"] + mx.get_cache_memory() + mx.get_active_memory()
        seen = time.monotonic()
    while limit - mx.get_active_memory() < ROOM and make_room():
        pass


def to_mac():
    """Keys of the layers that the Mac takes back."""
    return [k for k, w in parked.items() if w and k not in trip] + (trip[-missing:] if missing else [])


def ready(k):
    """The layer's weights are here."""
    global clock
    if k in layers:
        clock += 1
        layers[k] = clock
    if parked.get(k):
        coming[k] = parked[k]
    for o, name, data, dtype, shape in parked.pop(k, ()):
        o[name] = mx.array(data).view(dtype).reshape(shape)


def evaluate(*what, now=None):
    while True:
        try:
            mx.eval(*what)
            return coming.clear()
        except RuntimeError as e:
            if not full(e):
                raise
        if not make_room(now):
            raise RuntimeError("The card is out of memory, with no other layer to give back.")


AHEAD = int(os.environ.get("MLX_JACKET_AHEAD", 4))
built = 0


def ahead(out):
    """The card starts on every few layers while the graph of the next ones is still being built."""
    global built
    built += 1
    if AHEAD and built % AHEAD == 0 and size(out):
        start(out)


def start(*what):
    try:
        mx.async_eval(*what)
    except RuntimeError as e:
        if not full(e):
            raise  # the evaluation that needs it makes room


def size(out):
    """Numbers in a layer's result: an array or several."""
    if isinstance(out, mx.array):
        return out.size
    several = isinstance(out, (tuple, list)) and all(isinstance(a, mx.array) for a in out)
    return sum(a.size for a in out) if several else 0


def eager(layer, key):
    """In a model that is here whole: a long prompt goes layer by layer, so what a layer needs for itself is free for the next."""

    def __call__(self, *args, **kwargs):
        ready(key)
        out = super(cls, self).__call__(*args, **kwargs)
        if size(out) > LONG:
            evaluate(out, arrays([args, kwargs], []), now=key)
        else:
            ahead(out)
        return out

    cls = type(layer.__class__.__name__, (layer.__class__,), dict(
        __call__=__call__, __module__=layer.__class__.__module__, __qualname__=layer.__class__.__qualname__, _eager=layer.__class__))
    layer.__class__ = cls


def look(used):
    back = {}
    for k, o in used.items():
        far = [n for n, v in vars(o).items() if stays(k, n, v)]
        back[k] = {n: v for n, v in vars(o).items() if n not in far}, far
    return back


def run(calls, keep, ops=()):
    """The answer, and the arrays to compute with it."""
    global before, missing, metal
    missing = 0
    coming.clear()
    trip[:] = dict.fromkeys(k for c in calls for k in wholes.get(c[0], [c[0]]))
    look_ahead()
    out, used, between, news = None, {}, [], []

    def real(o):
        if isinstance(o, Prev):
            return out if o.part is None else out[o.part]
        if isinstance(o, State):
            if o.key not in states:
                states[o.key] = o.cls.__new__(o.cls)
            wanted[o.key] = o.want
            d = vars(states[o.key])
            d.update(o.attrs)
            for k in o.gone:
                d.pop(k, None)
            used[o.key] = states[o.key]
            return states[o.key]
        if isinstance(o, (list, tuple)):
            return type(o)(real(v) for v in o)
        if isinstance(o, dict):
            return {k: real(v) for k, v in o.items()}
        return o

    t0 = time.perf_counter()
    for new, state, name, args, kwargs in ops:  # a cache's own methods
        o = real(state)
        if new:  # kwargs: the class it must have
            made = copy.deepcopy(o) if name is None else getattr(o, name)(*real(args))
            if type(made) is not kwargs:
                raise TypeError(f"{type(o).__name__}.{name} gave a {type(made).__name__}, not a {kwargs.__name__}")
            used[new] = states[new] = made
        else:
            getattr(o, name)(*real(args), **real(kwargs))
    if not calls:
        return used, real
    for i, (layer, args, kwargs) in enumerate(calls):
        before = out
        ready(layer)
        args, kwargs = real(args), real(kwargs)
        boxes = [(b, b.copy()) for b in wire.boxes([*args, *kwargs.values()], [])]
        first = {} if metal or layer in tried else {k: copy.deepcopy(o) for k, o in used.items()}
        while True:
            try:
                out = modules[layer](*args, **kwargs)
                tried.add(layer)
                break
            except NoMetal:  # it has no other way
                metal = True
                for k, o in first.items():
                    vars(used[k]).clear()
                    vars(used[k]).update(vars(o))
            except RuntimeError as e:  # a layer that looks at its numbers itself. Once more only if it changed nothing
                if not full(e) or used or not make_room(layer):
                    raise
        news += [(i, j, *new) for j, b in enumerate(boxes) if (new := wire.changed(*b))]
        if size(out) > LONG:  # one by one: what a layer needs for itself is free for the next
            evaluate(out, arrays(used, []), now=layer)
        elif i < len(calls) - 1:
            ahead(out)
        if i in keep:
            between.append(out)
    times.append([time.perf_counter() - t0, 0])
    also = arrays([out, before, between], []), arrays(used, [])
    args = kwargs = boxes = None
    return (out, look(used), between, news), also


def fast_versions():
    """mlx-lm has some steps of its models as Metal kernels and loops over the tokens elsewhere: MLX's own ones for CUDA."""
    m = sys.modules.get("mlx_lm.models.gated_delta")
    if m and hasattr(mx.fast, "gated_delta_update") and not getattr(m, "_mlx_jacket", False):

        def gated_delta_ops(q, k, v, g, beta, state=None, mask=None):
            y, state = mx.fast.gated_delta_update(q, k, v, g, beta, initial_state=state, mask=mask)
            return y.astype(q.dtype), state

        m.gated_delta_ops, m._mlx_jacket = gated_delta_ops, True


def lost():
    """Whether the card takes no more work from this program, as after a bad address in a kernel."""
    try:
        mx.eval(mx.ones((2,)) + 1)
        return False
    except Exception as e:
        return "NVIDIA card stopped" in str(e)


def serve(w):
    def info():
        gc.collect()
        for _ in range(2):  # what its last work read is free after it, what was free goes back to the card after that
            mx.synchronize()
            mx.clear_cache()
        mx.synchronize()
        return mx.device_info(mx.Device(mx.DeviceType.gpu, 1))

    def fetch(key, name):
        return getattr(states[key], name)

    def ops(ops):
        used, _ = run([], [], ops)
        start(arrays(used, []))
        return look(used)

    def new(key, state, name, args):
        used, real = run([], [])
        o = states[key] = getattr(real(state), name)(*real(args))
        start(arrays([o, used], []))
        return (type(o), *look({0: o})[0]), look(used)

    def nbytes(key):
        return states[key].nbytes

    def run_here(f):
        f()

    def also(methods):
        """(class, name, method): what a program put on a cache's class on the Mac."""
        for cls, name, m in methods:
            setattr(cls, name, m)

    def paths(packages):
        for name, path in packages:
            try:
                importlib.import_module(name).__path__[:] = path
            except (ImportError, AttributeError, TypeError):
                pass  # it isn't needed here, or its layers say so when they come

    def put(key, module):
        global clock
        mx.eval(module.parameters())
        modules[key] = module
        clock += 1
        layers[key] = clock  # new isn't the longest unused
        fast_versions()
        mx.synchronize()
        mx.clear_cache()  # what brought the weights here

    def take(key):
        ready(key)
        del layers[key]
        m = modules.pop(key)
        for l in m.modules():
            l.__class__ = getattr(l.__class__, "_eager", l.__class__)
        return m

    def whole(key, module, inside):
        mx.eval(module.parameters())
        modules[key] = module
        fast_versions()
        wholes[key] = sorted(inside)
        for k in inside:
            if not hasattr(modules[k].__class__, "_eager"):
                eager(modules[k], k)

    def modes(changed):
        """Training or not, for every module of a layer."""
        for key, modes in changed:
            for m, mode in zip(modules[key].modules(), modes, strict=True):
                m._training = mode

    def drop(keys):
        for k in keys:
            states.pop(k, None)
            wanted.pop(k, None)
            modules.pop(k, None)
            tried.discard(k)
            parked.pop(k, None)
            layers.pop(k, None)
            wholes.pop(k, None)

    do = dict(run=run, whole=whole, info=info, fetch=fetch, ops=ops, new=new, also=also, run_here=run_here, nbytes=nbytes, look=lambda keys: look({k: states[k] for k in keys if k in states}), put=put, paths=paths, take=take, drop=drop, modes=modes, before=lambda: before, times=lambda: list(times), peak=lambda: mx.get_peak_memory())
    while True:
        try:
            what, args = w.recv()
            w.trim()  # the other side has read the last answer
        except EOFError:
            return
        except Exception:
            w.send(wire.pack((False, traceback.format_exc())))
            continue
        try:
            answer, also = do[what](*args), ()
            if what == "run":
                answer, also = answer
            answer = wire.pack((True, answer))
            args, t = None, time.perf_counter()
            w.send(answer, also, evaluate, to_mac if what == "run" else lambda: None)
            if what == "run":
                times[-1][1] = time.perf_counter() - t
            answer = None
            if what == "take":  # what left is also in what sent it, until Python looks for such things
                gc.collect()
                mx.synchronize()
                mx.clear_cache()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            args = also = None
            text = traceback.format_exc()
            w.send(wire.pack((None if lost() else False, text)))
            if lost():
                return


if __name__ == "__main__":
    mx.set_default_device(mx.Device(mx.DeviceType.gpu, 1))
    w = wire.Wire(socket.socket(fileno=int(sys.argv[1])))
    try:
        serve(w)
    finally:
        w.close()
