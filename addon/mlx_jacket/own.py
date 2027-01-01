"""Classes and functions that a script or a notebook defines itself (``__main__``). The card's program can't import them, so they are sent as
they are: their code, and of the script's names those that the code uses. Both programs run the same Python, so its own code format does.
A class is known by its key on both sides: sent back, or seen again, it is the same one."""

import dataclasses
import dis
import enum
import importlib
import marshal
import pickle
import sys
import types
import weakref

import mlx.core as mx

_GLOBAL = {"LOAD_GLOBAL", "LOAD_NAME"}
_WRITES = {"STORE_GLOBAL", "DELETE_GLOBAL"}
_NOT_SENT = {"__dict__", "__weakref__", "__annotations__", "__annotate__", "__annotate_func__", "__annotations_cache__", "__static_attributes__", "__firstlineno__", "_abc_impl"}
_SENTINELS = {id(getattr(dataclasses, n)): n for n in ("MISSING", "KW_ONLY", "_FIELD", "_FIELD_CLASSVAR", "_FIELD_INITVAR") if hasattr(dataclasses, n)}

_keys = weakref.WeakKeyDictionary()  # what was sent: its key
_sent = weakref.WeakValueDictionary()  # the other way round
_have = {}  # the card's side: key -> class or function
_compiled = {}  # of those, functions compiled there: id -> key (they stay in _have)
_world = {"__name__": "__main__", "__builtins__": __builtins__}  # and the names their code sees
_last = 0
methods = False  # while methods that a program put on someone else's class are sent: see reduce


def _key(o):
    global _last
    if o not in _keys:
        _last += 1
        _keys[o] = _last
        _sent[_last] = o
    return _keys[o]


def known(o):
    """On the card's side: the key of what came from the script."""
    if id(o) in _compiled:
        return _compiled[id(o)]
    return vars(o).get("_jacket_key") if isinstance(o, (type, types.FunctionType)) else None


def find(key):
    return _have[key] if key in _have else _sent[key]


def _names(code, kinds):
    found = {i.argval for i in dis.get_instructions(code) if i.opname in kinds}
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            found |= _names(c, kinds)
    return found


def _is_ours(o):
    return getattr(o, "__module__", None) == "__main__" and known(o) is None


def reduce(o):
    """What pickle's reducer_override returns for ``o``."""
    if id(o) in _SENTINELS:
        return getattr, (dataclasses, _SENTINELS[id(o)])
    if isinstance(o, types.ModuleType):
        if o.__name__ == "__main__":
            raise pickle.PicklingError("the script's own module can't be sent")
        return importlib.import_module, (o.__name__,)
    if isinstance(o, types.MappingProxyType):
        return proxy, (dict(o),)
    if isinstance(o, property):
        return property, (o.fget, o.fset, o.fdel, o.__doc__)
    if isinstance(o, (staticmethod, classmethod)):
        return type(o), (o.__func__,)
    if methods and isinstance(o, types.FunctionType) and not _is_ours(o) and not _named(o):
        cells = [_cell(o, n, c) for n, c in zip(o.__code__.co_freevars, o.__closure__ or ())]
        made = _key(o), marshal.dumps(o.__code__), o.__name__, len(cells), o.__module__
        return function, made, ({}, cells, o.__defaults__, o.__kwdefaults__, o.__qualname__, {}), None, None, function_filled
    if isinstance(o, types.FunctionType) and vars(o).get("_jacket_compiled") and isinstance(getattr(o, "__wrapped__", None), types.MethodType):
        return compiled, (_key(o), o.__wrapped__, o._jacket_compiled == "shapeless")  # a method of one object, often kept in it
    if isinstance(o, types.FunctionType) and _is_ours(o) and vars(o).get("_jacket_compiled"):
        return compiled, (_key(o), o.__wrapped__, o._jacket_compiled == "shapeless")
    if isinstance(o, types.FunctionType) and _is_ours(o):
        if w := _names(o.__code__, _WRITES):
            raise pickle.PicklingError(f"{o.__qualname__} changes the script's variable {sorted(w)[0]}, which the card's program doesn't share")
        cells = [_cell(o, n, c) for n, c in zip(o.__code__.co_freevars, o.__closure__ or ())]
        names = {n: o.__globals__[n] for n in sorted(_names(o.__code__, _GLOBAL)) if n in o.__globals__}
        extra = {k: v for k, v in vars(o).items() if k != "__wrapped__"}
        made = _key(o), marshal.dumps(o.__code__), o.__name__, len(cells)
        return function, made, (names, cells, o.__defaults__, o.__kwdefaults__, o.__qualname__, extra), None, None, function_filled
    if isinstance(o, type) and _is_ours(o):
        if isinstance(o, enum.EnumMeta) or "__slots__" in vars(o):
            raise pickle.PicklingError(f"{o.__qualname__} is a kind of class that can't be sent from a script: put it in a module")
        d = {k: v for k, v in vars(o).items() if k not in _NOT_SENT and k != "__module__"}
        return new_class, (_key(o), type(o), o.__name__, o.__bases__), (o.__qualname__, d), None, None, class_filled
    return NotImplemented


def _named(f):
    """Whether its module and name lead to it, which is how pickle sends a function."""
    o = sys.modules.get(f.__module__)
    for n in f.__qualname__.split("."):
        o = getattr(o, n, None)
    return o is f


def _cell(f, name, cell):
    try:
        return (cell.cell_contents,)
    except ValueError:  # nothing in it yet
        return ()


def function(key, code, name, cells, module="__main__"):
    """``module``: where it is from, if that isn't the script. That module is loaded here, and its names are what the code sees."""
    if key not in _have:
        world = _world if module == "__main__" else vars(importlib.import_module(module))
        _have[key] = types.FunctionType(marshal.loads(code), world, name, None, tuple(types.CellType() for _ in range(cells)))
        _have[key].__dict__["_jacket_key"] = key
        _have[key].__module__ = module
    return _have[key]


def function_filled(f, state):
    names, cells, f.__defaults__, f.__kwdefaults__, f.__qualname__, extra = state
    _world.update(names)  # the script's only
    for c, v in zip(f.__closure__ or (), cells):
        if v:
            c.cell_contents = v[0]
    f.__dict__.update(extra)


def proxy(d):
    return types.MappingProxyType(d)


def compiled(key, f, shapeless):
    if key not in _have:
        _have[key] = mx.compile(f, shapeless=shapeless)
        _compiled[id(_have[key])] = key
    return _have[key]


def new_class(key, meta, name, bases):
    if key not in _have:
        _have[key] = types.new_class(name, bases, {"metaclass": meta}, lambda d: d.update(__module__="__main__", _jacket_key=key))
    return _have[key]


def class_filled(c, state):
    c.__qualname__, d = state
    for k, v in d.items():
        setattr(c, k, v)
