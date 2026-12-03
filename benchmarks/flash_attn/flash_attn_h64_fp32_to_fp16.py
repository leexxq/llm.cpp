import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

try:
    from torch.nn.attention import sdpa_kernel, SDPBackend
    USE_NEW_SDPA_API = True
except ImportError:
    USE_NEW_SDPA_API = False


# ============================================================
# Configuration
# ============================================================

B = 4
S = 512
H = 12
D = 64

WARMUP = 50
ITERS = 200

device = "cuda"

torch.manual_seed(42)

assert torch.cuda.is_available()

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name())
print("Shape: B={}, H={}, S={}, D={}".format(B, H, S, D))


# ============================================================
# FP32 input
# shape: [B, H, S, D]
# ============================================================

q_fp32 = torch.randn(B, H, S, D, device=device, dtype=torch.float32)
k_fp32 = torch.randn(B, H, S, D, device=device, dtype=torch.float32)
v_fp32 = torch.randn(B, H, S, D, device=device, dtype=torch.float32)


# ============================================================
# Flash Attention
#
# FP32
#  ↓
# FP16
#  ↓
# Flash Attention
#  ↓
# FP32
# ============================================================

def flash_attention_fp32_io(q, k, v):

    q16 = q.to(torch.float16)
    k16 = k.to(torch.float16)
    v16 = v.to(torch.float16)

    if USE_NEW_SDPA_API:

        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):

            out16 = F.scaled_dot_product_attention(
                q16,
                k16,
                v16,
                dropout_p=0.0,
                is_causal=True,
            )

    else:

        # PyTorch 2.0 / 2.1 compatibility
        with torch.backends.cuda.sdp_kernel(
            enable_flash=True,
            enable_math=False,
            enable_mem_efficient=False,
        ):

            out16 = F.scaled_dot_product_attention(
                q16,
                k16,
                v16,
                dropout_p=0.0,
                is_causal=True,
            )

    return out16.float()


# ============================================================
# Benchmark helper
# ============================================================

def benchmark(func, q, k, v, warmup=50, iters=200):

    # warmup
    for _ in range(warmup):
        out = func(q, k, v)

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()

    for _ in range(iters):
        out = func(q, k, v)

    end.record()

    torch.cuda.synchronize()

    total_ms = start.elapsed_time(end)
    avg_ms = total_ms / iters

    # GPU-only time (CUPTI). This is the number comparable to the C++ benchmark,
    # which brackets only the kernel launches; avg_ms also contains the Python
    # and ATen dispatch cost of every call.
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(100):
            func(q, k, v)
        torch.cuda.synchronize()
    gpu_ms = sum(e.self_device_time_total for e in prof.key_averages()) / 1000.0 / 100

    return avg_ms, out, gpu_ms


# ============================================================
# Benchmark
# ============================================================

time_ms, output, gpu_ms = benchmark(
    flash_attention_fp32_io,
    q_fp32,
    k_fp32,
    v_fp32,
    warmup=WARMUP,
    iters=ITERS,
)

print()
print("========== Flash Attention ==========")
print("FP32 input -> FP16 FlashAttention -> FP32 output")
print(f"Average time: {time_ms:.4f} ms   (GPU {gpu_ms:.4f} ms)")
print("output dtype:", output.dtype)
print("output shape:", output.shape)

# ============================================================
# Pure FP16 Flash Attention
# ============================================================

q_fp16 = q_fp32.half()
k_fp16 = k_fp32.half()
v_fp16 = v_fp32.half()


def flash_attention_fp16(q, k, v):

    if USE_NEW_SDPA_API:

        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):

            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=0.0,
                is_causal=True,
            )

    else:

        with torch.backends.cuda.sdp_kernel(
            enable_flash=True,
            enable_math=False,
            enable_mem_efficient=False,
        ):

            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=0.0,
                is_causal=True,
            )


time_fp16, _, gpu_fp16 = benchmark(
    flash_attention_fp16,
    q_fp16,
    k_fp16,
    v_fp16,
    warmup=WARMUP,
    iters=ITERS,
)


print()
print("========== Pure FP16 Flash Attention ==========")
print(f"Average time: {time_fp16:.4f} ms   (GPU {gpu_fp16:.4f} ms)")


print()
print("========== Cast overhead ==========")
print(f"FP32 IO Flash Attention : {time_ms:.4f} ms")
print(f"Pure FP16 Flash         : {time_fp16:.4f} ms")
print(f"Extra overhead          : {time_ms - time_fp16:.4f} ms")
print(
    f"Cast overhead ratio     : "
    f"{(time_ms - time_fp16) / time_ms * 100:.2f}%"
)