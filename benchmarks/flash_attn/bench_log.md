
```bash
python -u "/root/llm.cpp/benchmarks/flash_attn/flash_attn_h64_fp32_to_fp16.py"
```


PyTorch: 2.4.0
GPU: NVIDIA GeForce RTX 3080
Shape: B=4, H=12, S=512, D=64

========== Flash Attention ==========
FP32 input -> FP16 FlashAttention -> FP32 output
Average time: 0.1353 ms
output dtype: torch.float32
output shape: torch.Size([4, 12, 512, 64])

========== Pure FP16 Flash Attention ==========
Average time: 0.0697 ms

========== Cast overhead ==========
FP32 IO Flash Attention : 0.1353 ms
Pure FP16 Flash         : 0.0697 ms
Extra overhead          : 0.0656 ms
Cast overhead ratio     : 48.46%


```bash
./benchmarks/benchcuda 
```

2026-12-02T15:01:35+00:00
Running ./benchmarks/benchcuda
Run on (20 X 5300 MHz CPU s)
CPU Caches:
  L1 Data 32 KiB (x10)
  L1 Instruction 32 KiB (x10)
  L2 Unified 256 KiB (x10)
  L3 Unified 20480 KiB (x1)
Load Average: 0.34, 0.46, 0.27
***WARNING*** CPU scaling is enabled, the benchmark real time measurements may be noisy and will incur extra overhead.
-------------------------------------------------------------------------------
Benchmark                                     Time             CPU   Iterations
-------------------------------------------------------------------------------
BM_FLASH_ATT_64/4/512/12/manual_time      0.160 ms        0.165 ms         3966