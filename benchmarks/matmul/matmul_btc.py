"""PyTorch side of benchmarks/matmul/matmul_btc.cpp.

Same shapes and the same deterministic inputs as the C++ benchmark, so the
checksums printed here and the "sum" / "sum_dX" / "sum_dW" counters printed by
./benchmarks/benchcuda should agree up to accumulation-order noise.

Each row is one of the five matmuls gpt2-124M performs per layer at the training
config B=4, T=512, C=768. The weight is (Oc, C), which is torch's nn.Linear
layout, so F.linear(x, w, b) is the exact counterpart of BatchMatmulNTForward.

IMPORTANT: the CUDA kernel runs on TF32 tensor cores (float inputs +
cutlass OpClassTensorOp + 16x8x8 instruction shape), while torch defaults to
true FP32 for matmul. Both modes are measured below; the TF32 row is the
like-for-like comparison, the FP32 row shows what the higher-precision
reference costs.

Run:  python matmul_btc.py
"""
import math

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

B, T, C = 4, 512, 768

# (in_features, out_features, name) -- weight is always (out_features, in_features)
SHAPES = [
    (C, 3 * C, "qkv"),
    (C, C, "att_proj"),
    (C, 4 * C, "fch"),
    (4 * C, C, "fcproj"),
    (C, 50304, "logits"),
]

warmup = 50
iters = 200


def fill(*shape):
    """v[i] = ((i * 37) % 1000) / 1024 - 0.5, identical to FillDeterministic in C++."""
    n = math.prod(shape)
    i = torch.arange(n, dtype=torch.int64)
    v = ((i * 37) % 1000).float() / 1024.0 - 0.5
    return v.reshape(shape).cuda()


def timeit(fn):
    """Wall time per call, i.e. what a Python training loop actually sees."""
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


def kernel_time(fn, kernel_iters=100):
    """GPU time per call, from CUPTI: removes the ~20 us Python/ATen dispatch.

    This is the column to compare with the C++ benchmark, which brackets only
    the kernel launches between two cudaEvents.
    """
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(kernel_iters):
            fn()
        torch.cuda.synchronize()
    total_us = sum(e.self_device_time_total for e in prof.key_averages())
    return total_us / 1000.0 / kernel_iters


def tflops(flops, ms):
    return flops / (ms * 1e-3) / 1e12


def run_shapes(mode):
    print(f"\n--- {mode} ---")
    print(f"{'shape':<24}{'fwd wall':>10}{'fwd gpu':>9}{'bwd wall':>10}{'bwd gpu':>9}"
          f"{'fwd TFLOPs':>12}{'bwd TFLOPs':>12}")

    for cin, cout, name in SHAPES:
        x = fill(B, T, cin)
        w = fill(cout, cin)
        b = fill(cout)
        label = f"{name} ({cin}->{cout})"

        # forward: no autograd involved, so this is pure kernel time like the C++ side
        fwd_fn = lambda: F.linear(x, w, b)
        fwd_ms = timeit(fwd_fn)
        fwd_gpu = kernel_time(fwd_fn)

        # backward: build the graph once, then time repeated backward passes.
        # retain_graph keeps the graph alive; grads accumulate, exactly like the
        # C++ kernel accumulating into d_inputs / d_weight.
        wg = w.clone().requires_grad_(True)
        y = F.linear(x, wg, b)
        gout = fill(B, T, cout)
        bwd_fn = lambda: y.backward(gout, retain_graph=True)
        bwd_ms = timeit(bwd_fn)
        bwd_gpu = kernel_time(bwd_fn)

        # checksum from one clean forward+backward, comparable to the C++ counters
        xc = x.clone().requires_grad_(True)
        wc = w.clone().requires_grad_(True)
        yc = F.linear(xc, wc, b)
        yc.backward(gout)
        sum_y = yc.double().sum().item()
        sum_dx = xc.grad.double().sum().item()
        sum_dw = wc.grad.double().sum().item()

        flops_fwd = 2.0 * B * T * cin * cout
        flops_bwd = 4.0 * B * T * cin * cout  # dX gemm + dW gemm

        print(
            f"{label:<24}{fwd_ms:>10.4f}{fwd_gpu:>9.4f}{bwd_ms:>10.4f}{bwd_gpu:>9.4f}"
            f"{tflops(flops_fwd, fwd_gpu):>12.2f}{tflops(flops_bwd, bwd_gpu):>12.2f}"
        )
        print(f"    checksums  sum={sum_y:.6e}  sum_dX={sum_dx:.6e}  sum_dW={sum_dw:.6e}")

        del x, w, b, wg, y, gout, xc, wc, yc
        torch.cuda.empty_cache()


def main():
    print(f"PyTorch: {torch.__version__}   GPU: {torch.cuda.get_device_name(0)}")
    print(f"B={B}  T={T}  C={C}  warmup={warmup}  iters={iters}")

    modes = [
        (True, "torch TF32 (allow_tf32=True) -- same math as the CUDA kernel"),
        (False, "torch FP32 (default) -- higher precision reference"),
    ]
    for allow_tf32, label in modes:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        run_shapes(label)

    print(
        "\nColumns: wall = loop time as a Python user sees it; gpu = CUPTI kernel time,\n"
        "         which is what the C++ benchmark measures (it brackets only the launches).\n"
        "Note: benchcuda runs in TF32, so compare its checksums against the TF32 block."
    )


if __name__ == "__main__":
    main()
