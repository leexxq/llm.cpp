"""Generate the benchmark figures referenced by the project README.

Numbers are the gpt2-124M training shapes (B=4, T=512, C=768) measured on an
RTX 3080 / CUDA 12.4 / PyTorch 2.4.0. Re-measure with:

    ./build/benchmarks/benchcuda --benchmark_repetitions=3
    python benchmarks/matmul/matmul_btc.py
    python benchmarks/layernorm/layernorm_btc.py
    python benchmarks/flash_attn/flash_attn_h64_fp32_to_fp16.py     # fwd
python benchmarks/flash_attn/flash_attn_bwd_h64.py              # bwd

and update the dicts below (they are plain numbers on purpose: the figure is a
record of one measurement session, not something to recompute from parses).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SHAPES = ["qkv\n768->2304", "att_proj\n768->768", "fch\n768->3072",
          "fcproj\n3072->768", "logits\n768->50304"]

# ---- matmul, milliseconds, B=4 T=512 -------------------------------------
MM = {
    "cpp":        {"fwd": [0.182, 0.062, 0.205, 0.282, 4.140],
                   "bwd": [0.458, 0.274, 0.701, 0.628, 11.000]},
    "torch_tf32": {"fwd": [0.4208, 0.1398, 0.4471, 0.4418, 6.7010],
                   "bwd": [0.3877, 0.2010, 0.5976, 0.5066, 7.4944]},
    "torch_fp32": {"fwd": [0.5846, 0.2038, 0.7770, 0.7387, 12.0265],
                   "bwd": [0.5760, 0.1806, 0.7375, 0.6712, 9.7935]},
}

# ---- layernorm, (B*T) x C = 2048 x 768, eps 1e-5 --------------------------
LN = {
    "cpp":        {"fwd": 0.0340, "bwd": 0.1200},
    "torch":      {"fwd": 0.0285, "bwd": 0.1142},
}
LN_BYTES = {"fwd": 2 * 2048 * 768 * 4 + 2 * 768 * 4 + 2 * 2048 * 4,
            "bwd": 3 * 2048 * 768 * 4 + 3 * 768 * 4 + 2 * 2048 * 4}

# ---- flash attention, B=4 H=12 S=512 D=64, causal -----------------------
# The kernel uses different tensor-core dtypes in the two directions, so each
# direction gets its own torch counterpart (see the README table).
FA_FWD = {
    "this kernel\n(fp32 io, tf32+fp16 mma)": 0.166,
    "torch fp32 io\n-> fp16 flash -> fp32": 0.1516,
    "torch\npure fp16": 0.0742,
}
FA_BWD = {
    "this kernel\n(bf16 mma)": 0.581,
    "torch bf16\n(matches kernel)": 0.2855,
    "torch\nfp16": 0.2846,
    "torch\nfp32 math": 1.5435,
}

C_CPP, C_T32, C_F32 = "#2a6fdb", "#e08a1e", "#7a7a7a"


def fig_matmul():
    x = np.arange(len(SHAPES))
    w = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, part, title in ((axes[0], "fwd", "Matmul forward  (T=512, B=4)"),
                            (axes[1], "bwd", "Matmul backward  (dX + dW + db)")):
        ax.bar(x - w, MM["cpp"][part], w, label="this kernel (TF32)", color=C_CPP)
        ax.bar(x, MM["torch_tf32"][part], w, label="torch TF32", color=C_T32)
        ax.bar(x + w, MM["torch_fp32"][part], w, label="torch FP32", color=C_F32)
        ax.set_yscale("log")
        ax.set_ylabel("ms (log scale)")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(SHAPES, fontsize=8)
        ax.grid(axis="y", ls=":", alpha=0.5)
        for i, v in enumerate(MM["cpp"][part]):
            ax.text(i - w, v * 1.12, f"{v:g}", ha="center", fontsize=7, color=C_CPP)
        ax.legend(fontsize=8)
    fig.suptitle("gpt2-124M matmul shapes, RTX 3080", fontsize=11)
    fig.tight_layout()
    fig.savefig("matmul.png", dpi=140)
    plt.close(fig)


def fig_matmul_speedup():
    fwd = [t / c for c, t in zip(MM["cpp"]["fwd"], MM["torch_tf32"]["fwd"])]
    bwd = [t / c for c, t in zip(MM["cpp"]["bwd"], MM["torch_tf32"]["bwd"])]
    x = np.arange(len(SHAPES))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(x - 0.2, fwd, 0.4, label="forward", color=C_CPP)
    ax.bar(x + 0.2, bwd, 0.4, label="backward", color="#9dbfe8")
    ax.axhline(1.0, color="k", lw=1)
    ax.text(len(SHAPES) - 0.55, 1.04, "parity", fontsize=8)
    for i, (f, b) in enumerate(zip(fwd, bwd)):
        ax.text(i - 0.2, f + 0.03, f"{f:.2f}x", ha="center", fontsize=7)
        ax.text(i + 0.2, b + 0.03, f"{b:.2f}x", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(SHAPES, fontsize=8)
    ax.set_ylabel("speedup  (torch TF32 ms / this kernel ms)")
    ax.set_title("Matmul: this kernel vs torch TF32, >1 means the kernel is faster")
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("matmul_speedup.png", dpi=140)
    plt.close(fig)


def fig_layernorm():
    parts = ["fwd", "bwd"]
    labels = ["forward", "backward"]
    cpp_gbs = [LN_BYTES[p] / LN["cpp"][p] * 1e-6 for p in parts]
    th_gbs = [LN_BYTES[p] / LN["torch"][p] * 1e-6 for p in parts]
    x = np.arange(len(parts))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.bar(x - 0.2, cpp_gbs, 0.4, label="this kernel", color=C_CPP)
    ax.bar(x + 0.2, th_gbs, 0.4, label="torch", color=C_T32)
    for i, p in enumerate(parts):
        ax.text(i - 0.2, cpp_gbs[i] + 8, f"{LN['cpp'][p]:.3f} ms", ha="center", fontsize=7)
        ax.text(i + 0.2, th_gbs[i] + 8, f"{LN['torch'][p]:.3f} ms", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("GB/s (higher is better)")
    ax.set_title("LayerNorm 2048x768: both are bandwidth bound")
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("layernorm.png", dpi=140)
    plt.close(fig)


def fig_flash_attn():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, data, title in (
        (axes[0], FA_FWD, "forward  (fp32 in/out)"),
        (axes[1], FA_BWD, "backward  (fp32 in/out)"),
    ):
        names = list(data)
        vals = [data[n] for n in names]
        colors = [C_CPP] + [C_T32, C_F32, "#c9c9c9"][: len(names) - 1]
        bars = ax.bar(names, vals, color=colors, width=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.03, f"{v:.3f}",
                    ha="center", fontsize=8)
        ax.set_ylabel("ms")
        ax.set_title(title)
        ax.set_ylim(0, max(vals) * 1.2)
        ax.grid(axis="y", ls=":", alpha=0.5)
        plt.setp(ax.get_xticklabels(), fontsize=7.5)
    fig.suptitle("Flash attention, causal, B=4 H=12 S=512 D=64", fontsize=11)
    fig.tight_layout()
    fig.savefig("flash_attn.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    fig_matmul()
    fig_matmul_speedup()
    fig_layernorm()
    fig_flash_attn()
    print("wrote matmul.png, matmul_speedup.png, layernorm.png, flash_attn.png")
