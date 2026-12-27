"""cpu_reads.py: a CPU step on what the card is still computing must see the finished result (the CPU takes its input's address early)"""
import mlx.core as mx
card = mx.Device(mx.gpu, 1); bad = 0
a = mx.random.normal((3000, 3000), key=mx.random.key(0), stream=card) / 60; mx.eval(a); mx.synchronize(card)
def work(k):
    h = a * k
    for _ in range(12): h = mx.tanh(mx.matmul(h, a, stream=card), stream=card)
    return h
mx.set_default_device(card)
for i in range(12):
    want = work(i + 1); mx.eval(want); mx.synchronize(card); want = mx.array(want, copy=True) if False else mx.contiguous(want, stream=mx.cpu); mx.eval(want)
    h = work(i + 1)
    if i % 3 == 1: mx.async_eval(h)                      # given to the card in an evaluation of its own
    if i % 3 == 2: g = mx.negative(h); mx.async_eval(g)  # also read by the card
    got = mx.multiply(h, mx.array(1.0), stream=mx.cpu); mx.eval(got)
    ok = mx.array_equal(got, want, stream=mx.cpu).item(); bad += not ok
print(f"CPU reads: {bad} wrong"); raise SystemExit(bad)
