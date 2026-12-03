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


## End-to-end training on CPU: llm.c vs llm.cpp

Both programs train GPT-2 124M on `tiny_shakespeare` with the reference
hyperparameters — **B = 4, T = 64, 41 steps (0-40)** — on the same machine,
entirely on the CPU. The raw logs are [llm.c.log](llm.c.log) and
[ours.log](ours.log).

### Test machine

| item | value |
|---|---|
| Machine | MacBook Air (Mac16,12) |
| CPU | Apple M4, 10 cores (4 performance + 6 efficiency) |
| Memory | 16 GB unified memory |
| OS | macOS 15.5 (24F74), arm64 |
| Toolchain | Apple clang 17.0.0, CMake 4.1.0, libomp 22.1.6 |
| GPU | Apple M4 8-core GPU — not used; both runs are CPU-only |

### Total training time

The totals sum the per-step time printed by each program. Both timers cover
batch loading, forward, backward and the optimizer update, and exclude
validation, text generation and process start-up.

| implementation | command | log | total (41 steps) | mean per step |
|---|---|---|---|---|
| llm.c `train_gpt2` | `./train_gpt2` | [llm.c.log](llm.c.log) | 77.69 s | 1895 ms |
| **llm.cpp `traingpt2`** | **`./traingpt2 -b 4 -t 64 -i 40`** | [ours.log](ours.log) | **48.08 s** | **1173 ms** |

**llm.cpp is 1.62x faster end-to-end: 48.08 s vs 77.69 s, 29.6 s less in
total (1173 ms vs 1895 ms per step).** Excluding the first (warm-up) step, the
totals are 46.87 s vs 75.18 s, still 1.60x.

Both are optimized CPU builds: llm.c with its default `-O3 -ffast-math` +
OpenMP build (llm.c `f1e2ace`), and llm.cpp with CMake `Release`
(`-O3 -DNDEBUG -march=native -ffast-math`), Eigen and OpenMP. Both also start
from the same initialization — the first validation loss is 5.325528 for
llm.c and 5.325415 for llm.cpp.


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

### How the numbers are measured

Both sides report **GPU/kernel time**, not Python wall time:

- C++ brackets only the kernel launches between two `cudaEvent`s
  (`--benchmark_repetitions=3`, the tables use the minimum).
- PyTorch is measured with CUPTI through `torch.profiler`, which removes the
  ~20 us of Python/ATen dispatch per call. The scripts print both `wall` and
  `gpu`; only `gpu` is quoted here. To see why that matters: one `F.linear` on a
  1x1 tensor costs **22.1 us**, so on the small shapes the wall figure is
  dominated by dispatch, not by the GPU.

Two things are matched deliberately:

- **dtype** — the matmul kernel runs on TF32 tensor cores, so torch is measured
  with `torch.backends.cuda.matmul.allow_tf32 = True`. torch's FP32 column is
  reference only.
- **I/O contract** — the attention kernels take fp32 and return fp32, so the
  torch counterpart must do the same casting instead of just being handed
  low-precision tensors. For the backward this changes the answer by ~20%, so
  that section lists both a *native dtype* and a *same contract* row.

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
Measured on an RTX 3080 (10 GB, sm_86, 68 SMs), CUDA 12.4, PyTorch 2.4.0.
Absolute numbers move by ~10-20% with machine load.

### Matmul

`y = x @ W^T + b` with the weight stored as `(Oc, C)` — the same layout as
`torch.nn.Linear.weight`, so the Python side is literally `F.linear(x, w, b)`.
Backward is `dX = dY @ W`, `dW = X^T @ dY`, `db = colsum(dY)`; `dW` is a single
non-batched `(C, Oc, B*T)` GEMM over the whole batch.

**Forward** (GPU ms):

| shape (C -> Oc) | kernel | torch TF32 | torch FP32 | kernel vs TF32 |
|---|---|---|---|---|
| qkv 768 -> 2304     | **0.183** | 0.421 | 0.573 | 2.30x faster |
| att_proj 768 -> 768 | **0.062** | 0.141 | 0.197 | 2.28x faster |
| fch 768 -> 3072     | **0.204** | 0.440 | 0.765 | 2.16x faster |
| fcproj 3072 -> 768  | **0.281** | 0.473 | 0.740 | 1.68x faster |
| logits 768 -> 50304 | **3.990** | 6.648 | 11.86 | 1.67x faster |

**Backward** (GPU ms, dX + dW + db):

| shape (C -> Oc) | kernel | torch TF32 | torch FP32 | kernel vs TF32 |
|---|---|---|---|---|
| qkv 768 -> 2304     | 0.446 | **0.395** | 0.567 | 1.13x slower |
| att_proj 768 -> 768 | 0.263 | **0.196** | 0.169 | 1.34x slower |
| fch 768 -> 3072     | 0.680 | **0.589** | 0.715 | 1.15x slower |
| fcproj 3072 -> 768  | 0.628 | **0.528** | 0.629 | 1.19x slower |
| logits 768 -> 50304 | 10.50 | **7.438** | 9.677 | 1.41x slower |

torch wins the backward because it fuses `dX`, `dW` and `db` into one call per
step, while this implementation launches two GEMMs plus a column-sum kernel.
(Curiosity worth knowing: for `att_proj` torch's *FP32* backward is faster than
its TF32 one — cuBLAS picks a different kernel for that shape.)

![matmul forward/backward](benchmarks/figures/matmul.png)

![matmul speedup](benchmarks/figures/matmul_speedup.png)

### LayerNorm

`(B*T) x C = 2048 x 768`, `eps = 1e-5` (the kernel's `eplison`, matching
torch's default). Purely bandwidth bound, so GB/s is the meaningful metric:

| pass | kernel | GB/s | torch | GB/s | |
|---|---|---|---|---|---|
| forward  | 0.0330 ms | 382 | **0.0273 ms** | 462 | 1.21x slower |
| backward | 0.1260 ms | 150 | **0.1066 ms** | 177 | 1.18x slower |

![layernorm](benchmarks/figures/layernorm.png)

### Flash attention

Causal, B=4 H=12 S=512 D=64, T=512. Both directions keep **fp32 in/out**, but
they use different tensor-core dtypes internally, so each direction needs its
own torch counterpart:

| direction | what the kernel does internally | fair torch counterpart |
|---|---|---|
| forward  | `S = QK^T` on **TF32** (`F32TF32TF32F32`, Q,K stay float in smem), `P@V` on **FP16** (`F32F16F16F32`, V cast to `half_t`) | fp32 -> **fp16** SDPA -> fp32 |
| backward | all five GEMMs on **BF16** (`F32BF16BF16F32`, Q,K,V,P,dO staged as bf16) | fp32 -> **bf16** SDPA -> fp32 grads |

Both use the flash-v2 style backward that reuses the saved `O` and `logsumexp`
instead of recomputing them from scratch, and the kernel's extra `att_D`
workspace is a small scratch buffer, so the scope matches.

**Forward** (GPU ms):

| implementation | time |
|---|---|
| this kernel (fp32 io, tf32 + fp16 mma) | 0.166 |
| torch fp32 io -> fp16 flash -> fp32 | **0.164** |
| torch pure fp16 — half the traffic, not the same contract | 0.075 |

**Backward** (GPU ms):

| implementation | time |
|---|---|
| this kernel (bf16 mma, fp32 io) | 0.535 |
| torch bf16 + fp32 io — same contract | **0.342** |
| torch bf16 native — half the traffic | 0.278 |
| torch fp16 + fp32 io | 0.325 |
| torch fp32 (math backend) | 1.510 |

So on identical I/O the split is: forward at parity (0.166 vs 0.164),
backward 1.57x behind. Two caveats when reading the backward number:

- Moving to fp16/bf16 I/O would make this kernel look much better, but it does
  not support that yet — it is fp32 in/out by design.
- The backward starts one CTA per `(b, h)` = **48 CTAs on a 68-SM GPU**, and
  each CTA walks the whole 512-token sequence. That under-utilisation, not the
  dtype, is the main reason it trails torch; splitting along the sequence
  dimension is the obvious next step.

![flash attention](benchmarks/figures/flash_attn.png)

### Notes on reading these numbers

1. **The matmul kernel runs on TF32.** `ElementInputA = float` with
   `OpClassTensorOp` and `InstructionShape<16,8,8>` make CUTLASS take the TF32
   tensor-core path (`gpt2/cuda/matmul.cu`), while torch defaults to true FP32.
   Measured 39-48 TFLOPs, above the 3080's 29.8 TFLOPs FP32 peak and in line
   with its 59.5 TFLOPs TF32 peak.

2. **The checksums are a cross-check, not decoration.** Both sides fill buffers
   with the same deterministic values (`v[i] = ((i*37)%1000)/1024 - 0.5`), so
   the `sum` / `sum_dX` / `sum_dW` counters printed by `benchcuda` line up with
   the checksums printed by the Python scripts (5-6 significant digits for
   matmul and layernorm, which validates layout, bias and batch slicing).
   Those values are exactly representable in TF32, so they cannot detect
   TF32-vs-FP32 — note 1 covers that separately.

3. **Attention checksums are not a good equality test.** Its gradients are near
   zero-mean, so a sum over 1.5M elements cancels: the kernel's `sum_dQKV`
   differs from torch's by ~5% purely from bf16 rounding. The meaningful check
   there is elementwise: against an fp32 SDPA reference the kernel agrees to
   7e-3 / 3e-3 / 9e-3 (dQ/dK/dV, max relative), i.e. bf16 precision.

4. **LayerNorm reports `sum|dX|`.** A layernorm input gradient is zero-mean per
   row, so its plain sum cancels to rounding noise; the benchmark sums
   magnitudes instead.
