"""PyTorch side of benchmarks/layernorm/layernorm_btc.cpp.

LayerNorm in gpt2 normalises over the channel axis, so the workload is
(B*T) x C = 2048 x 768 with B=4, T=512, C=768. The CUDA kernel uses eps=1e-5
(see eplison in gpt2/cuda/layernorm.cu), which is torch's default as well.

Same deterministic inputs as the C++ benchmark, so the "sum" / "sum_dX" /
"sum_dgamma" counters printed by ./benchmarks/benchcuda and the checksums
printed here should agree up to fp32 summation-order noise.

Run:  python layernorm_btc.py
"""
import math

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

B, T, C = 4, 512, 768
EPS = 1e-5

warmup = 50
iters = 500  # small kernel, so more iterations for a stable average


def fill(*shape):
    """v[i] = ((i * 37) % 1000) / 1024 - 0.5, identical to FillDeterministic in C++."""
    n = math.prod(shape)
    i = torch.arange(n, dtype=torch.int64)
    v = ((i * 37) % 1000).float() / 1024.0 - 0.5
    return v.reshape(shape).cuda()


def timeit(fn):
    """Wall time per call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def kernel_time(fn, kernel_iters=200):
    """GPU time per call from CUPTI, comparable to the C++ benchmark."""
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(kernel_iters):
            fn()
        torch.cuda.synchronize()
    total_us = sum(e.self_device_time_total for e in prof.key_averages())
    return total_us / 1000.0 / kernel_iters


def gbps(nbytes, ms):
    return nbytes / (ms * 1e-3) / 1e9


def main():
    x = fill(B, T, C)
    gamma = fill(C)
    beta = fill(C)
    gout = fill(B, T, C)

    # forward: no autograd, so this is pure kernel time like the C++ side
    fwd_fn = lambda: F.layer_norm(x, (C,), gamma, beta, EPS)
    fwd_ms = timeit(fwd_fn)
    fwd_gpu = kernel_time(fwd_fn)

    # backward: build the graph once, then time repeated backwards.
    # Grads accumulate across the timed calls, exactly like the C++ kernel
    # accumulating into d_inputs / d_gamma / d_beta.
    xr = x.clone().requires_grad_(True)
    gr = gamma.clone().requires_grad_(True)
    y = F.layer_norm(xr, (C,), gr, beta, EPS)
    bwd_fn = lambda: y.backward(gout, retain_graph=True)
    bwd_ms = timeit(bwd_fn)
    bwd_gpu = kernel_time(bwd_fn)

    # checksum from one clean forward + backward
    xc = x.clone().requires_grad_(True)
    gc = gamma.clone().requires_grad_(True)
    yc = F.layer_norm(xc, (C,), gc, beta, EPS)
    yc.backward(gout)
    sum_y = yc.double().sum().item()
    # dX is zero-mean per row, so a plain sum is just rounding noise; the sum of
    # magnitudes is the meaningful checksum (same as abs_dX on the C++ side).
    abs_dx = xc.grad.abs().double().sum().item()
    sum_dgamma = gc.grad.double().sum().item()

    rows = B * T
    fwd_bytes = 2 * rows * C * 4 + 2 * C * 4 + 2 * rows * 4
    bwd_bytes = 3 * rows * C * 4 + 3 * C * 4 + 2 * rows * 4

    print(f"PyTorch: {torch.__version__}   GPU: {torch.cuda.get_device_name(0)}")
    print(f"rows=B*T={rows}  C={C}  eps={EPS}  warmup={warmup}  iters={iters}\n")
    print(f"layernorm fwd : wall {fwd_ms:7.4f} ms  gpu {fwd_gpu:7.4f} ms"
          f"   {gbps(fwd_bytes, fwd_gpu):7.1f} GB/s (gpu)")
    print(f"layernorm bwd : wall {bwd_ms:7.4f} ms  gpu {bwd_gpu:7.4f} ms"
          f"   {gbps(bwd_bytes, bwd_gpu):7.1f} GB/s (gpu)")
    print("\nwall = Python loop time, gpu = CUPTI kernel time (what the C++ benchmark measures)")
    print(f"\nchecksums  sum={sum_y:.6e}  abs_dX={abs_dx:.6e}  sum_dgamma={sum_dgamma:.6e}")
    print(
        "\nNote: the C++ benchmark reports the same checksums as sum / abs_dX / sum_dgamma.\n"
        "      They should match this output to ~5 significant digits."
    )


if __name__ == "__main__":
    main()
