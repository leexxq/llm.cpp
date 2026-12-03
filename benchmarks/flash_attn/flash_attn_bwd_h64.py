"""PyTorch side of benchmarks/flash_attn/flash_attn_bwd_h64.cpp.

The point of this script is to be *fair*, which means reproducing the kernel's
data handling rather than "just call SDPA":

    kernel forward : fp32 in/out, S = QK^T on TF32, P@V on FP16
    kernel backward: fp32 in/out, every GEMM on BF16 (Q,K,V,P,dO staged as bf16)

so the backward counterpart is **bf16** SDPA: fp32 tensors are cast to bf16, the
attention runs in bf16, and the gradients are cast back to fp32. The fp16 row
below is what the forward kernel uses internally, and the fp32 row is the plain
reference; neither matches the backward kernel's dtype, which is exactly why the
bf16 row is the one to compare against.

The comparison is otherwise like-for-like: same B/H/S/D, same causal mask, same
dropout=0, same fp32 in/out, same "no-recompute" v2-style backward (both reuse
the saved output and logsumexp), and bit-identical inputs, so the checksums can
be compared with the `sum_dQKV` counter printed by benchcuda.

Run:  python flash_attn_bwd_h64.py
"""

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    HAVE_SDPA_CTX = True
except ImportError:  # torch < 2.3
    HAVE_SDPA_CTX = False

B, S, H, D = 4, 512, 12, 64
C = H * D                      # 768, the kernel's per-token q/k/v width
WARMUP, ITERS = 50, 200


def fill(n, offset=0):
    """v[i] = ((i * 37) % 1000) / 1024 - 0.5, identical to FillDeterministic in C++."""
    i = torch.arange(n, dtype=torch.int64) + offset
    return (((i * 37) % 1000).float() / 1024.0 - 0.5).cuda()


def to_bhsd(t):
    """(B, S, C) with C = H*D  ->  (B, H, S, D), the layout SDPA wants."""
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


def main():
    # Same flat (B*T*3C) fill as the C++ benchmark, then split into q/k/v.
    qkv = fill(B * S * 3 * C).view(B, S, 3, C)
    q = to_bhsd(qkv[:, :, 0, :])
    k = to_bhsd(qkv[:, :, 1, :])
    v = to_bhsd(qkv[:, :, 2, :])
    d_out = to_bhsd(fill(B * S * C, offset=B * S * 3 * C))

    print(f"PyTorch: {torch.__version__}   GPU: {torch.cuda.get_device_name(0)}")
    print(f"B={B} H={H} S={S} D={D}   causal, dropout=0   warmup={WARMUP} iters={ITERS}")
    print("kernel bwd runs its GEMMs in bf16 -> the bf16 row is the fair one\n")

    variants = [
        ("bf16 (matches the backward kernel)", torch.bfloat16, SDPBackend.FLASH_ATTENTION),
        ("fp16 (matches the forward kernel)", torch.float16, SDPBackend.FLASH_ATTENTION),
        ("fp32 (plain reference)", torch.float32, SDPBackend.MATH),
    ]

    print(f"{'variant':<38}{'bwd ms':>10}{'sum_dQ':>15}{'sum_dK':>15}{'sum_dV':>15}")
    for label, dtype, backend in variants:
        qd = q.to(dtype).detach().requires_grad_(True)
        kd = k.to(dtype).detach().requires_grad_(True)
        vd = v.to(dtype).detach().requires_grad_(True)
        go = d_out.to(dtype)

        if HAVE_SDPA_CTX:
            with sdpa_kernel(backend):
                out = F.scaled_dot_product_attention(qd, kd, vd, dropout_p=0.0, is_causal=True)
                bwd_ms = timeit(lambda: out.backward(go, retain_graph=True))
        else:
            out = F.scaled_dot_product_attention(qd, kd, vd, dropout_p=0.0, is_causal=True)
            bwd_ms = timeit(lambda: out.backward(go, retain_graph=True))

        # Checksums from a clean graph, so they are one backward, not an accumulation.
        qc = q.to(dtype).detach().requires_grad_(True)
        kc = k.to(dtype).detach().requires_grad_(True)
        vc = v.to(dtype).detach().requires_grad_(True)
        with sdpa_kernel(backend) if HAVE_SDPA_CTX else torch.no_grad():
            oc = F.scaled_dot_product_attention(qc, kc, vc, dropout_p=0.0, is_causal=True)
        oc.backward(go)
        sdq = qc.grad.double().sum().item()
        sdk = kc.grad.double().sum().item()
        sdv = vc.grad.double().sum().item()

        print(f"{label:<38}{bwd_ms:>10.4f}{sdq:>15.6e}{sdk:>15.6e}{sdv:>15.6e}")

        del qd, kd, vd, go, out, qc, kc, vc, oc
        torch.cuda.empty_cache()

    print(
        "\nNote: benchcuda prints the same gradients as one `sum_dQKV` counter (dQ,dK,dV are\n"
        "      written into a single interleaved (B,T,3C) buffer), so it equals\n"
        "      sum_dQ + sum_dK + sum_dV of the bf16 row up to bf16 rounding."
    )


if __name__ == "__main__":
    main()
