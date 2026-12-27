"""A model on two GPUs: the NVIDIA card is filled first, the Mac's GPU has what doesn't fit.

``Module.load_weights`` does it by itself when there is a card and the Mac's GPU is the default device. A model that fits
goes to the card whole; of a bigger one, as many layers as fit. A module that is on the card runs there: what it makes
(also a cache) stays there, and only what goes from one GPU to the other is copied.

``MLX_CARD_LAYERS``: how many layers at most, 0 to use only the Mac's GPU. ``MLX_CARD_RESERVE``: GB of the card's memory
kept for the work itself (by default a fifth of it, at least 1).
"""

import os
import weakref

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

_classes = {}  # a module's class -> the same class running on the card
_placed = []  # (weak reference to a module on the card, its bytes)
_free = 0  # the card's free memory before those


def _on_card(cls):
    if cls not in _classes:

        def __call__(self, *args, **kwargs):
            before = mx._enter_card()
            try:
                return cls.__call__(self, *args, **kwargs)
            finally:
                mx._leave_card(before)

        _classes[cls] = type(
            cls.__name__,
            (cls,),
            {
                "__call__": __call__,
                "__module__": cls.__module__,
                "__qualname__": cls.__qualname__,
                "__doc__": cls.__doc__,
                "_mlx_card": True,
            },
        )
    return _classes[cls]


def on_card(module):
    """Whether :func:`place` put this module on the card."""
    return getattr(type(module), "_mlx_card", False)


def _bytes(module):
    return sum(a.nbytes for _, a in tree_flatten(module.parameters()))


def _put(module):
    card = mx.Device(mx.DeviceType.gpu, 1)
    module.update(tree_map(lambda a: mx.contiguous(a, stream=card), module.parameters()))
    if not on_card(module):
        module.__class__ = _on_card(type(module))


def _layers(module):
    """The lists of layers in a model, not those inside a layer, as (list, bytes), the biggest first."""
    found = []

    def look(value):
        items = value.values() if isinstance(value, dict) else value
        for v in list(items):
            if isinstance(v, (list, tuple)):
                if len(v) > 3 and all(module.is_module(m) for m in v):
                    found.append((v, sum(_bytes(m) for m in v)))
                else:
                    look(v)
            elif isinstance(v, dict):
                look(v)

    look(module)
    return sorted(found, key=lambda x: -x[1])


def place(model, layers=None):
    """Put as much of ``model`` on the NVIDIA card as fits. Returns how many layers went there and how many there are.

    Args:
        model (Module): The model, with its weights.
        layers (int, optional): How many layers at most. Default: all that fit.
    """
    global _free
    if layers is None and (e := os.environ.get("MLX_CARD_LAYERS")):
        layers = int(e)
    lists = _layers(model)
    total = sum(len(l) for l, _ in lists)
    if (
        layers == 0
        or mx.default_device() != mx.Device(mx.DeviceType.gpu, 0)
        or mx.device_count(mx.DeviceType.gpu) < 2
    ):
        return 0, total

    # New weights for a model that is there already: to the same places
    if there := [m for m in model.modules() if on_card(m)]:
        for m in there:
            _put(m)
        return sum(on_card(m) for l, _ in lists for m in l) or total, total

    _placed[:] = [(r, n) for r, n in _placed if r() is not None]
    try:
        info = mx.device_info(mx.Device(mx.DeviceType.gpu, 1))
        mx.new_stream(mx.Device(mx.DeviceType.gpu, 1))
    except RuntimeError:  # another program has the card's memory
        return 0, total
    if not _placed:
        _free = info["free_memory"]
    reserve = os.environ.get("MLX_CARD_RESERVE")
    reserve = (
        float(reserve) * 2**30 if reserve else max(info["total_memory"] / 5, 2**30)
    )
    room = _free - reserve - sum(n for _, n in _placed)

    def put(m, n):
        nonlocal room
        _put(m)
        _placed.append((weakref.ref(m), n))
        room -= n

    if (n := _bytes(model)) <= room and (layers is None or layers >= total > 0):
        put(model, n)
        return total, total
    count = 0
    for l, _ in lists:
        for m in l:
            n = _bytes(m)
            if n > room or (layers is not None and count >= layers):
                return count, total
            put(m, n)
            count += 1
    return count, total
