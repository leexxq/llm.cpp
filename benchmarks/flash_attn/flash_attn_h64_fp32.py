import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

B = 4
S = 512 
H = 12
D = 64

warmup = 50
iters = 200

q = torch.randn(B, H, S, D, device="cuda", dtype=torch.float32)
k = torch.randn_like(q)
v = torch.randn_like(q)


def fp32_attention(q, k, v):
    with sdpa_kernel(SDPBackend.MATH):
        F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=0.0,
            is_causal=True,
        )


# warmup
for _ in range(warmup):
    fp32_attention(q, k, v)

torch.cuda.synchronize()


start = torch.cuda.Event(enable_timing=True)
end   = torch.cuda.Event(enable_timing=True)

start.record()

for _ in range(iters):
    fp32_attention(q, k, v)

end.record()

torch.cuda.synchronize()

total_ms = start.elapsed_time(end)
avg_ms = total_ms / iters

print(f"FP32 CUDA SDPA: {avg_ms:.4f} ms")
print("dtype:", out.dtype)