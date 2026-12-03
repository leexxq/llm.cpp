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


def tflops(flops, ms):
    return flops / (ms * 1e-3) / 1e12


def run_shapes(mode):
    print(f"\n--- {mode} ---")
    print(f"{'shape':<28}{'fwd ms':>10}{'fwd TFLOPs':>13}{'bwd ms':>10}{'bwd TFLOPs':>13}")

    for cin, cout, name in SHAPES:
        x = fill(B, T, cin)
        w = fill(cout, cin)
        b = fill(cout)
        label = f"{name} ({cin}->{cout})"

        # forward: no autograd involved, so this is pure kernel time like the C++ side
        fwd_ms = timeit(lambda: F.linear(x, w, b))

        # backward: build the graph once, then time repeated backward passes.
        # retain_graph keeps the graph alive; grads accumulate, exactly like the
        # C++ kernel accumulating into d_inputs / d_weight.
        wg = w.clone().requires_grad_(True)
        y = F.linear(x, wg, b)
        gout = fill(B, T, cout)
        bwd_ms = timeit(lambda: y.backward(gout, retain_graph=True))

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
            f"{label:<28}{fwd_ms:>10.4f}{tflops(flops_fwd, fwd_ms):>13.2f}"
            f"{bwd_ms:>10.4f}{tflops(flops_bwd, bwd_ms):>13.2f}"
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
        "\nNote: the C++ benchmark reports sum / sum_dX / sum_dW as counters and runs in\n"
        "      TF32, so compare its checksums against the TF32 block above."
    )


if __name__ == "__main__":
    main()
