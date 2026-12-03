// Flash attention **backward** benchmark, same skeleton as flash_attn_h64.cpp.
//
// What the kernel does with the data (this is why the PyTorch counterpart has
// to match the dtypes -- see flash_attn_bwd_h64.py):
//
//   forward : fp32 in/out; S = QK^T on TF32 tensor cores (Q,K stay float in
//             shared memory, MMA = SM80_16x8x8_F32TF32TF32F32_TN), P@V on FP16
//             tensor cores (V is cast to half_t, MMA = SM80_16x8x16_F32F16F16F32)
//   backward: fp32 in/out; Q,K,V,P,dO are staged as **bf16** and all five GEMMs
//             run on SM80_16x8x16_F32BF16BF16F32_TN with fp32 accumulation
//
// So the like-for-like torch reference for *_this_* file is bf16 SDPA, and for
// the forward file it is fp16 SDPA. Both sides only store fp32 in/out.
//
// The backward needs the forward's output O and logsumexp (flash-attention-v2
// style: no recomputation from scratch), exactly like the trainer keeps those
// activations, so the benchmark runs one forward first -- outside the timing.
#include <benchmark/benchmark.h>

#include "cuda/attention.cuh"
#include "cuda/devvector.cuh"
#include "cuda/error.cuh"
#include "cuda/pinvector.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kWarmup = 10;
// One timed sample = kRepeat launches, so cudaEvent overhead stays negligible.
constexpr int kRepeat = 10;

// Deterministic fill, identical to the one in matmul_btc.cpp / layernorm_btc.cpp
// and reproducible from Python: v[i] = ((i * 37) % 1000) / 1024 - 0.5
void FillDeterministic(gpt2cuda::PinVecf &v, std::int64_t offset = 0) {
	for (std::size_t i = 0; i < v.size(); ++i) {
		v[i] = static_cast<float>(((static_cast<std::int64_t>(i) + offset) * 37) % 1000) / 1024.0f - 0.5f;
	}
}

double Sum(const gpt2cuda::PinVecf &v) {
	double s = 0.0;
	for (std::size_t i = 0; i < v.size(); ++i) {
		s += static_cast<double>(v[i]);
	}
	return s;
}

double TeraFlops(double flops, double ms) {
	return ms > 0.0 ? flops / (ms * 1e-3) / 1e12 : 0.0;
}

} // namespace

// dQ, dK, dV -- written into one interleaved (B*T*3C) buffer, same layout as the
// kernel's `inputs`, and the Python side rebuilds that layout from its flat fill.
static void BM_FLASH_ATT_BWD_64(benchmark::State &state) {
	const int B = static_cast<int>(state.range(0));
	const int T = static_cast<int>(state.range(1));
	const int NH = static_cast<int>(state.range(2));
	const int Hc = 64;
	const int C = Hc * NH;
	const int C3 = 3 * C;

	gpt2cuda::PinVecf inputs_h(static_cast<std::size_t>(B) * T * C3);
	gpt2cuda::PinVecf d_outputs_h(static_cast<std::size_t>(B) * T * C);
	FillDeterministic(inputs_h);
	FillDeterministic(d_outputs_h, static_cast<std::int64_t>(B) * T * C3); // different stream of values

	gpt2cuda::DevVecf inputs_d(inputs_h);
	gpt2cuda::DevVecf d_outputs_d(d_outputs_h);
	gpt2cuda::DevVecf outputs_d(static_cast<std::size_t>(B) * T * C);
	gpt2cuda::DevVecf logsumexp_d(static_cast<std::size_t>(B) * NH * T);
	gpt2cuda::DevVecf d_inputs_d(static_cast<std::size_t>(B) * T * C3);
	gpt2cuda::DevVecf att_D(static_cast<std::size_t>(B) * NH * T); // workspace of the bwd kernel

	cudaStream_t stream;
	CUDA_CHECK(cudaStreamCreate(&stream));
	cudaEvent_t start, stop;
	CUDA_CHECK(cudaEventCreate(&start));
	CUDA_CHECK(cudaEventCreate(&stop));

	// The backward consumes O and logsumexp produced by the forward.
	gpt2cuda::BatchCausalAttentionForward(outputs_d, logsumexp_d, inputs_d, B, T, C3, NH, stream);
	CUDA_CHECK(cudaStreamSynchronize(stream));

	for (int i = 0; i < kWarmup; ++i) {
		gpt2cuda::BatchCausalAttentionBackward(d_inputs_d, att_D, d_outputs_d, outputs_d, inputs_d, logsumexp_d,
				B, T, C3, NH, stream);
	}
	CUDA_CHECK(cudaStreamSynchronize(stream));

	// Reference gradients from a single call, outside the timed region.
	gpt2cuda::PinVecf d_inputs_h(static_cast<std::size_t>(B) * T * C3);
	d_inputs_d.to(d_inputs_h, stream);
	CUDA_CHECK(cudaStreamSynchronize(stream));
	const double checksum = Sum(d_inputs_h);

	double last_ms = 0.0;
	for (auto _ : state) {
		CUDA_CHECK(cudaEventRecord(start, stream));
		for (int i = 0; i < kRepeat; ++i) {
			gpt2cuda::BatchCausalAttentionBackward(d_inputs_d, att_D, d_outputs_d, outputs_d, inputs_d, logsumexp_d,
					B, T, C3, NH, stream);
		}
		CUDA_CHECK(cudaEventRecord(stop, stream));
		CUDA_CHECK(cudaEventSynchronize(stop));

		float ms = 0.f;
		CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
		last_ms = ms / kRepeat;
		state.SetIterationTime(last_ms / 1000.0);
	}

	// Four T x T x Hc matmuls per (b, h): dV = P^T dO, dP = dO V^T, dQ = dP K,
	// dK = dP^T Q -- dense tile count, the causal mask skips roughly half of it.
	const double flops = 4.0 * 2.0 * T * T * Hc * B * NH;
	state.counters["TFLOPs(dense)"] = TeraFlops(flops, last_ms);
	state.counters["sum_dQKV"] = checksum;

	CUDA_CHECK(cudaEventDestroy(start));
	CUDA_CHECK(cudaEventDestroy(stop));
	CUDA_CHECK(cudaStreamDestroy(stream));
}

// B=4, T=512, NH=12 -> Hc=64, the gpt2-124M training config.
// T must be a multiple of the kernel's 64x64 tiles.
BENCHMARK(BM_FLASH_ATT_BWD_64)
	->Args({4, 512, 12})
	->UseManualTime()
	->Unit(benchmark::kMillisecond);
