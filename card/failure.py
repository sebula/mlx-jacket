"""failure.py [HOW ...]: a kernel that fails on the card. MLX must raise, and nothing may wait forever: each case is a
process of its own, since CUDA takes no more work from a process after such an error. Without arguments: all cases."""
import os, signal, subprocess, sys, threading, time

HOWS = ("eval", "async", "sync", "item", "cpu", "cpu_async", "mac", "mac_async", "beside", "thread", "many", "exit", "mac_after")


def case(how):
    import mlx.core as mx

    card, mac = mx.Device(mx.gpu, 1), mx.Device(mx.gpu, 0)
    mx.set_default_device(card)
    a = mx.arange(64).astype(mx.int32)
    mx.eval(a)
    k = mx.fast.cuda_kernel(name="bad", input_names=["a"], output_names=["o"], source="*(int*)((char*)o + 1 + 4 * threadIdx.x) = a[0];")
    y = k(inputs=[a], output_shapes=[(64,)], output_dtypes=[mx.int32], grid=(32, 1, 1), threadgroup=(32, 1, 1))[0]
    t = time.time()

    def go():
        if how == "eval": mx.eval(y)
        if how == "async": mx.async_eval(y); mx.eval(y + 1)
        if how == "sync": mx.async_eval(y); mx.synchronize()
        if how == "item": mx.async_eval(y); time.sleep(0.5); return y[0].item()
        if how == "cpu": mx.eval(mx.contiguous(y + 1, stream=mx.cpu) + 1)
        if how == "cpu_async": z = mx.add(y, 1, stream=mx.cpu); mx.async_eval(z); time.sleep(0.5); return z.tolist()
        if how == "mac": mx.eval(mx.add(y, 1, stream=mac))
        if how == "mac_async": mx.async_eval(y); z = mx.add(y, 1, stream=mac); mx.async_eval(z); return z.tolist()
        if how == "beside": mx.eval(mx.add(mx.ones((8,), stream=mac), 1, stream=mac), y)  # only waited for
        if how == "many":  # more work than fits before it waits
            z = y
            for i in range(3000): z = z + 1
            mx.eval(z)
        if how == "exit": mx.async_eval(y); time.sleep(0.5); sys.exit(0)
        if how == "mac_after": mx.eval(y)

    def told():
        try:
            print("NO ERROR", go(), flush=True)
            return False
        except Exception as e:
            print(f"raised after {time.time() - t:.2f} s: {str(e)[:150]}", flush=True)
            return "NVIDIA card stopped" in str(e)

    if how == "thread":  # started here, waited for in another thread
        mx.async_eval(y)
        got = []
        def wait():
            try: got.append(("NO ERROR", y.tolist()))
            except Exception as e: got.append(("raised", str(e)[:150]))
        w = threading.Thread(target=wait); w.start(); w.join()
        print(*got[0], flush=True)
        ok = got[0][0] == "raised"
    else:
        ok = told()
    for i in range(2):  # the card stays closed for this process, and says so
        try: mx.eval(mx.ones((4,)) + i); print("then NO ERROR"); ok = False
        except Exception as e:
            if "NVIDIA card stopped" not in str(e): print("then:", str(e)[:150], flush=True); ok = False
    z = mx.add(mx.ones((4,), stream=mac), 1, stream=mac)  # the Mac's GPU and the CPU go on
    assert z.tolist() == [2.0] * 4
    assert mx.add(mx.ones((4,), stream=mx.cpu), 1, stream=mx.cpu).tolist() == [2.0] * 4
    sys.exit(0 if ok else 1)


if len(sys.argv) == 3 and sys.argv[1] == "--case":
    case(sys.argv[2])
hows, bad = sys.argv[1:] or HOWS, 0
for how in hows:
    t = time.time()
    p = subprocess.Popen([sys.executable, __file__, "--case", how], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        out = p.communicate(timeout=20)[0]
        r = "ok" if p.returncode == 0 else f"WRONG ({p.returncode})"
    except subprocess.TimeoutExpired:
        p.kill(); out = p.communicate()[0]; r = "WRONG: waits forever"
    bad += r != "ok"
    print(f"{how:10} {r}  {time.time() - t:.1f} s  {out.strip()}", flush=True)
print(f"{len(hows)} cases, {bad} wrong")
sys.exit(bool(bad))
