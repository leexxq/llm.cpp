# llm.cpp
[llm.c](https://github.com/karpathy/llm.c "llm.c") is implemented using modern C++.

- Quickly build using CMake [cmake](https://github.com/kitware/cmake)
- Based on GTest testing framework [googletest](https://github.com/google/googletest)
- Accelerate training using the Eigen library and OpenMP. [eigen](https://github.com/PX4/eigen)
- Optimize performance using pprof [pprof](https://github.com/google/pprof)
- Provides a mindmap to demonstrate training-related architecture and related knowledge. 

![mindmap](https://github.com/leexxq/llm.cpp/blob/main/mindmap.png)



## Quick start


```bash
# Download train datasets
# For Chinese users, this might require a bit of magic (see "Proxy" below).
bash ./download_data_pack.sh

# Build
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j
./traingpt2
```

### Proxy (optional)

`download_data_pack.sh` accepts a proxy for every network request it makes. If you only have a local proxy, pass its port and the rest is filled in for you:

```bash
bash ./download_data_pack.sh -p 7890                 # shorthand for http://127.0.0.1:7890
bash ./download_data_pack.sh --proxy http://127.0.0.1:7890
```


## Faster training

### OpenMP (optional)

#### macOS
```bash
brew install libomp
```

#### Ubuntu
```bash
sudo apt-get install libomp-dev
```


## Tests
```bash
cd build
cmake -DENABLE_TESTS=ON ..
make -j gpt2test
./tests/gpt2test
```

## CUDA
### Requirement
1. CUDA version 12.4 or newer
2. [CUDA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus) 8.0 or newer

### Install CUTLASS Submodule
```bash
git submodule update --init --recursive
```

### Enable CUDA

```bash
cd build
#Initial build command
cmake -DENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/path/to/your/nvcc ..
```

### CUDA Implement Unit Tests
```bash
cd build
cmake -DENABLE_TESTS=ON ..
make -j gpt2cudatest
# run unit tests
./test/gpt2cudatest
```


## Benchmarks

`benchmarks/` holds one directory per operator. Each has a
[google-benchmark](https://github.com/google/benchmark) driver and a PyTorch
script that measures the identical workload with identical deterministic
inputs, so the two sides can be compared and cross-checked. All shapes are the
gpt2-124M training config: **B=4, T=512, C=768**.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON -DENABLE_CUDA_BENCH=ON
cmake --build build --target benchcuda -j

./build/benchmarks/benchcuda                                  # everything
./build/benchmarks/benchcuda --benchmark_filter=Matmul        # one operator
./build/benchmarks/benchcuda --benchmark_repetitions=3        # min/median/...

python benchmarks/matmul/matmul_btc.py                        # PyTorch side
python benchmarks/layernorm/layernorm_btc.py
python benchmarks/flash_attn/flash_attn_h64_fp32_to_fp16.py   # flash fwd
python benchmarks/flash_attn/flash_attn_bwd_h64.py            # flash bwd

python benchmarks/figures/make_figures.py                     # regenerate the plots
```

A **Release** build is required — a Debug build measures unoptimised code.
Measured on an RTX 3080 (10 GB, sm_86, 68 SMs) with CUDA 12.4 and PyTorch 2.4.0.
Absolute numbers move by ~20% with machine load, so the C++ column is the best
of 3 repetitions and both sides were measured in the same session.

### Matmul

`y = x @ W^T + b` with the weight stored as `(Oc, C)` — the same layout as
`torch.nn.Linear.weight`, so the Python side is literally `F.linear(x, w, b)`.
Backward is `dX = dY @ W`, `dW = X^T @ dY`, `db = colsum(dY)`; `dW` is a single
non-batched `(C, Oc, B*T)` GEMM over the whole batch.

| shape (C -> Oc) | forward: kernel | torch TF32 | torch FP32 | backward: kernel | torch TF32 | torch FP32 |
|---|---|---|---|---|---|---|
| qkv 768 -> 2304     | **0.182 ms** | 0.421 ms | 0.585 ms | 0.458 ms | **0.388 ms** | 0.576 ms |
| att_proj 768 -> 768 | **0.062 ms** | 0.140 ms | 0.204 ms | 0.274 ms | **0.201 ms** | 0.181 ms |
| fch 768 -> 3072     | **0.205 ms** | 0.447 ms | 0.777 ms | 0.701 ms | **0.598 ms** | 0.738 ms |
| fcproj 3072 -> 768  | **0.282 ms** | 0.442 ms | 0.739 ms | 0.628 ms | **0.507 ms** | 0.671 ms |
| logits 768 -> 50304 | **4.140 ms** | 6.701 ms | 12.03 ms | 11.00 ms | **7.494 ms** | 9.794 ms |

![matmul forward/backward](benchmarks/figures/matmul.png)

**Forward is 1.6-2.3x faster than torch TF32** (and 3x faster than torch FP32);
**backward is 1.2-1.5x slower**, because torch fuses `dX`, `dW` and `db` into one
cuBLAS call per step while this implementation launches two GEMMs and a separate
column-sum kernel.

![matmul speedup](benchmarks/figures/matmul_speedup.png)

### LayerNorm

`(B*T) x C = 2048 x 768`, `eps = 1e-5` (the kernel's `eplison`, which matches
torch's default). Purely bandwidth bound, so GB/s is the meaningful metric.

| pass | kernel | GB/s | torch | GB/s |
|---|---|---|---|---|
| forward  | 0.034 ms | 371 | **0.0285 ms** | 443 |
| backward | 0.120 ms | 158 | **0.1142 ms** | 165 |

![layernorm](benchmarks/figures/layernorm.png)

### Flash attention

Causal, B=4 H=12 S=512 D=64, T=512. Both directions keep **fp32 in/out**, but
they use different tensor-core dtypes internally, so a fair comparison needs a
different torch counterpart for each — this is the part that is easy to get
wrong by just calling `F.scaled_dot_product_attention` on fp32:

| direction | what the kernel does internally | fair torch counterpart |
|---|---|---|
| forward  | `S = QK^T` on **TF32** (`F32TF32TF32F32`, Q,K stay float in smem), `P@V` on **FP16** (`F32F16F16F32`, V cast to `half_t`) | fp32 -> **fp16** SDPA -> fp32 |
| backward | all five GEMMs on **BF16** (`F32BF16BF16F32`, Q,K,V,P,dO staged as bf16) | fp32 -> **bf16** SDPA -> fp32 grads |

The backward also reuses the forward's output `O` and `logsumexp` (flash-v2
style, no recomputation from scratch), which is what SDPA's flash backward does
too, so the two are comparable.

**Forward** (`flash_attn_h64.cpp`):

| implementation | time |
|---|---|
| this kernel (fp32 io, tf32 + fp16 mma) | 0.166 ms |
| torch fp32 io -> fp16 flash -> fp32 | 0.152 ms |
| torch pure fp16 | 0.074 ms |

**Backward** (`flash_attn_bwd_h64.cpp`, 4 GEMMs per (b,h), ~0.58 ms):

| implementation | time |
|---|---|
| this kernel (bf16 mma) | 0.581 ms |
| torch bf16 — same dtype as the kernel | **0.286 ms** |
| torch fp16 — same dtype as the forward | 0.285 ms |
| torch fp32 (math backend) | 1.544 ms |

![flash attention](benchmarks/figures/flash_attn.png)

The backward trails torch's flash kernel by ~2x. The reason is visible in the
launch config: it starts one CTA per `(b, h)` — 48 CTAs on a 68-SM GPU — so
almost a third of the GPU idles and each CTA walks the whole 512-token sequence.
The forward at least gets away with 0.166 ms because it only does two GEMMs.

Numerical cross-check of the backward (max relative error over all elements,
against SDPA): dQ 7.0e-3, dK 3.1e-3, dV 8.6e-3 vs an **fp32** reference, and
8.0e-3 / 7.9e-3 / 1.3e-2 vs a **bf16** reference — i.e. the kernel sits at bf16
precision, as configured. Consequence: the `sum_dQKV` counter printed by
`benchcuda` differs from the sum of torch's bf16 gradients by ~5%. That is
cancellation in the sum (gradients are zero-mean-ish), not an error; compare the
elementwise figures, not the checksums, for this operator.

### Notes on reading these numbers

1. **The matmul kernel runs on TF32.** `ElementInputA = float` plus
   `OpClassTensorOp` and `InstructionShape<16,8,8>` make CUTLASS pick the TF32
   tensor-core path (`gpt2/cuda/matmul.cu`), while torch defaults to true FP32.
   `matmul_btc.py` measures both; the TF32 column is the like-for-like one.
   The measured 39-48 TFLOPs is above the 3080's 29.8 TFLOPs FP32 peak and in
   line with its 59.5 TFLOPs TF32 peak.

2. **The checksums are a cross-check, not decoration.** Both sides fill their
   buffers with the same deterministic values
   (`v[i] = ((i*37)%1000)/1024 - 0.5`), so the `sum` / `sum_dX` / `sum_dW`
   counters printed by `benchcuda` can be compared with the checksums printed by
   the Python scripts. They currently agree to 5-6 significant digits, which
   validates the data path (layout, bias, batch slicing). Note these values are
   exactly representable in TF32, so they cannot detect TF32-vs-FP32 on their
   own — hence note 1.

3. **LayerNorm's `sum|dX|`.** A layernorm input gradient is zero-mean per row,
   so its plain sum cancels to rounding noise; the benchmark reports the sum of
   magnitudes instead.


