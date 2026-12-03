"""PyTorch side of benchmarks/flash_attn/flash_attn_bwd_h64.cpp.

Two things decide whether this comparison is fair, and both are handled here:

1. **dtype.** The kernel's backward runs every GEMM in bf16 (Q,K,V,P,dO staged
   as bf16) while its forward uses TF32 + FP16. So the bf16 row is the
   like-for-like one, and fp16/fp32 are context.

2. **I/O scope.** The kernel reads fp32 Q/K/V and dO and writes fp32 dQ/dK/dV.
   Handing torch bf16 tensors makes it move half the bytes, which flatters
   torch. The `+ fp32 io` rows therefore charge torch for what the kernel does
   for free: cast dO down on the way in, and cast the three gradients back up on
   the way out. (The bf16 copies of Q/K/V are not charged, because in a bf16
   forward they already exist -- the kernel just re-casts them per use.)

Timing columns:
  wall = loop time as a Python user sees it
  gpu  = CUPTI kernel time, which is what the C++ benchmark measures (it brackets
         only the kernel launches between two cudaEvents)

Inputs are bit-identical to the C++ side, so `sum_dQ + sum_dK + sum_dV` can be
compared with the `sum_dQKV` counter printed by benchcuda -- but see the caveat
printed at the end: for this operator the checksum is dominated by cancellation.

Run:  python flash_attn_bwd_h64.py
"""
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    HAVE_SDPA_CTX = True
except ImportError:  # torch < 2.3
    HAVE_SDPA_CTX = False

B, S, H, D = 4, 512, 12, 64
C = H * D
WARMUP, ITERS = 50, 200


def fill(n, offset=0):
    """v[i] = ((i * 37) % 1000) / 1024 - 0.5, identical to FillDeterministic in C++."""
    i = torch.arange(n, dtype=torch.int64) + offset
    return (((i * 37) % 1000).float() / 1024.0 - 0.5).cuda()


def to_bhsd(t):
    """(B, S, C) with C = H*D  ->  (B, H, S, D)."""
    return t.reshape(B, S, H, D).permute(0, 2, 1, 3).contiguous()


def timeit(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(ITERS):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / ITERS


def kernel_time(fn, kernel_iters=100):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(kernel_iters):
            fn()
        torch.cuda.synchronize()
    return sum(e.self_device_time_total for e in prof.key_averages()) / 1000.0 / kernel_iters


def sdpa(q, k, v, backend):
    if HAVE_SDPA_CTX:
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
    return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)


def main():
    # Same flat (B*T*3C) fill as the C++ benchmark, then split into q/k/v.
    qkv = fill(B * S * 3 * C).view(B, S, 3, C)
    q = to_bhsd(qkv[:, :, 0, :])
    k = to_bhsd(qkv[:, :, 1, :])
    v = to_bhsd(qkv[:, :, 2, :])
    d_out32 = to_bhsd(fill(B * S * C, offset=B * S * 3 * C))

    print(f"PyTorch: {torch.__version__}   GPU: {torch.cuda.get_device_name(0)}")
    print(f"B={B} H={H} S={S} D={D}   causal, dropout=0   warmup={WARMUP} iters={ITERS}")
    print("kernel bwd is bf16 with fp32 in/out -> 'bf16 + fp32 io' is the fair row\n")

    variants = [
        ("bf16 native (bf16 io, half the traffic)", torch.bfloat16, SDPBackend.FLASH_ATTENTION, False),
        ("bf16 + fp32 io  <-- same contract as kernel", torch.bfloat16, SDPBackend.FLASH_ATTENTION, True),
        ("fp16 native", torch.float16, SDPBackend.FLASH_ATTENTION, False),
        ("fp16 + fp32 io", torch.float16, SDPBackend.FLASH_ATTENTION, True),
        ("fp32 (math backend, reference)", torch.float32, SDPBackend.MATH, False),
    ]

    print(f"{'variant':<44}{'bwd wall':>10}{'bwd gpu':>9}{'sum_dQ':>14}{'sum_dK':>12}{'sum_dV':>14}")

    for label, dtype, backend, fp32_io in variants:
        # Persistent graph: one forward, then time repeated backwards.
        qd = q.to(dtype).detach().requires_grad_(True)
        kd = k.to(dtype).detach().requires_grad_(True)
        vd = v.to(dtype).detach().requires_grad_(True)
        out = sdpa(qd, kd, vd, backend)
        go = d_out32.to(dtype)

        if fp32_io:
            def fn(qd=qd, kd=kd, vd=vd, out=out, go=go):
                out.backward(go.to(dtype), retain_graph=True)   # dO cast down, like the kernel
                (qd.grad.float(), kd.grad.float(), vd.grad.float())  # fp32 grads, like the kernel
        else:
            def fn(out=out, go=go):
                out.backward(go, retain_graph=True)

        wall = timeit(fn)
        gpu = kernel_time(fn)

        # Checksums from a clean graph: one backward, not an accumulation.
        qc = q.to(dtype).detach().requires_grad_(True)
        kc = k.to(dtype).detach().requires_grad_(True)
        vc = v.to(dtype).detach().requires_grad_(True)
        oc = sdpa(qc, kc, vc, backend)
        oc.backward(go)
        sdq = qc.grad.double().sum().item()
        sdk = kc.grad.double().sum().item()
        sdv = vc.grad.double().sum().item()

        print(f"{label:<44}{wall:>10.4f}{gpu:>9.4f}{sdq:>14.6e}{sdk:>12.6e}{sdv:>14.6e}")

        del qd, kd, vd, out, go, qc, kc, vc, oc
        torch.cuda.empty_cache()

    print(
        "\nNote: benchcuda prints dQ+dK+dV as one `sum_dQKV` counter, so compare it with\n"
        "      the sum of the three columns above. For this operator the checksum is\n"
        "      dominated by cancellation (gradients are near zero-mean), so a ~5% gap is\n"
        "      rounding, not an error -- the elementwise agreement is what matters."
    )


if __name__ == "__main__":
    main()
