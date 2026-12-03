// Matmul benchmark for the CUDA backend, in the same shape as
// benchmarks/flash_attn/flash_attn_h64.cpp.
//
// Shapes are the ones the training actually runs for gpt2-124M at
// B=4, T=512, C=768, weight always stored as (Oc, C) -- which is exactly
// torch's nn.Linear.weight layout, so matmul_btc.py can use F.linear and
// compare like for like.
#include <benchmark/benchmark.h>

#include "cuda/devvector.cuh"
#include "cuda/error.cuh"
#include "cuda/matmul.cuh"
#include "cuda/pinvector.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kWarmup = 10;
// One timed sample = kRepeat kernel launches, so that cudaEvent overhead
// (~a few us) does not dominate the ~100 us these kernels take.
constexpr int kRepeat = 10;

// Deterministic fill, reproducible from Python (see matmul_btc.py):
//     v[i] = ((i * 37) % 1000) / 1024 - 0.5
// The integer part and 1/1024 are both exact in fp32, so the "sum" counter
// printed here and the checksum printed by the Python script are comparable.
void FillDeterministic(gpt2cuda::PinVecf &v) {
	for (std::size_t i = 0; i < v.size(); ++i) {
		v[i] = static_cast<float>((static_cast<int64_t>(i) * 37) % 1000) / 1024.0f - 0.5f;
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

// y[b] = x[b] @ w^T + bias, w stored as (Oc, C).
static void BM_MatmulNTForward(benchmark::State &state) {
	const int B = static_cast<int>(state.range(0));
	const int T = static_cast<int>(state.range(1));
	const int C = static_cast<int>(state.range(2));
	const int Oc = static_cast<int>(state.range(3));

	gpt2cuda::PinVecf inputs_h(static_cast<std::size_t>(B) * T * C);
	gpt2cuda::PinVecf weight_h(static_cast<std::size_t>(Oc) * C);
	gpt2cuda::PinVecf bias_h(Oc);
	gpt2cuda::PinVecf outputs_h(static_cast<std::size_t>(B) * T * Oc);
	FillDeterministic(inputs_h);
	FillDeterministic(weight_h);
	FillDeterministic(bias_h);

	gpt2cuda::DevVecf inputs_d(inputs_h);
	gpt2cuda::DevVecf weight_d(weight_h);
	gpt2cuda::DevVecf bias_d(bias_h);
	gpt2cuda::DevVecf outputs_d(outputs_h.size());

	cudaStream_t stream;
	CUDA_CHECK(cudaStreamCreate(&stream));
	cudaEvent_t start, stop;
	CUDA_CHECK(cudaEventCreate(&start));
	CUDA_CHECK(cudaEventCreate(&stop));

	for (int i = 0; i < kWarmup; ++i) {
		gpt2cuda::BatchMatmulNTForward(outputs_d, inputs_d, weight_d, bias_d, B, T, C, Oc, stream);
	}
	CUDA_CHECK(cudaStreamSynchronize(stream));

	// One reference run copied back, outside the timed region: gives the Python
	// script something to compare against (same checksum => same computation).
	outputs_d.to(outputs_h, stream);
	CUDA_CHECK(cudaStreamSynchronize(stream));
	const double checksum = Sum(outputs_h);

	double last_ms = 0.0;
	for (auto _ : state) {
		CUDA_CHECK(cudaEventRecord(start, stream));
		for (int i = 0; i < kRepeat; ++i) {
			gpt2cuda::BatchMatmulNTForward(outputs_d, inputs_d, weight_d, bias_d, B, T, C, Oc, stream);
		}
		CUDA_CHECK(cudaEventRecord(stop, stream));
		CUDA_CHECK(cudaEventSynchronize(stop));

		float ms = 0.f;
		CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
		last_ms = ms / kRepeat;
		state.SetIterationTime(last_ms / 1000.0);
	}

	// 2 flops per multiply-add of the (T,Oc) output.
	state.counters["TFLOPs"] = TeraFlops(2.0 * B * T * C * Oc, last_ms);
	state.counters["sum"] = checksum;

	CUDA_CHECK(cudaEventDestroy(start));
	CUDA_CHECK(cudaEventDestroy(stop));
	CUDA_CHECK(cudaStreamDestroy(stream));
}

// dX = dY @ W, dW = X^T @ dY, db = column sum of dY.
static void BM_MatmulNTBackward(benchmark::State &state) {
	const int B = static_cast<int>(state.range(0));
	const int T = static_cast<int>(state.range(1));
	const int C = static_cast<int>(state.range(2));
	const int Oc = static_cast<int>(state.range(3));

	gpt2cuda::PinVecf inputs_h(static_cast<std::size_t>(B) * T * C);
	gpt2cuda::PinVecf weight_h(static_cast<std::size_t>(Oc) * C);
	gpt2cuda::PinVecf d_outputs_h(static_cast<std::size_t>(B) * T * Oc);
	gpt2cuda::PinVecf d_inputs_h(static_cast<std::size_t>(B) * T * C);
	gpt2cuda::PinVecf d_weight_h(static_cast<std::size_t>(C) * Oc);
	gpt2cuda::PinVecf d_bias_h(Oc);
	FillDeterministic(inputs_h);
	FillDeterministic(weight_h);
	FillDeterministic(d_outputs_h);

	gpt2cuda::DevVecf inputs_d(inputs_h);
	gpt2cuda::DevVecf weight_d(weight_h);
	gpt2cuda::DevVecf d_outputs_d(d_outputs_h);
	gpt2cuda::DevVecf d_inputs_d(d_inputs_h.size());
	gpt2cuda::DevVecf d_weight_d(d_weight_h.size());
	gpt2cuda::DevVecf d_bias_d(Oc);

	cudaStream_t stream;
	CUDA_CHECK(cudaStreamCreate(&stream));
	cudaEvent_t start, stop;
	CUDA_CHECK(cudaEventCreate(&start));
	CUDA_CHECK(cudaEventCreate(&stop));

	// The kernel accumulates into d_inputs/d_weight/d_bias (the trainer calls
	// ZeroGrad between steps), so zero once here for the reference run.
	d_inputs_d.zero(stream);
	d_weight_d.zero(stream);
	d_bias_d.zero(stream);
	CUDA_CHECK(cudaStreamSynchronize(stream));

	for (int i = 0; i < kWarmup; ++i) {
		gpt2cuda::BatchMatmulNTBackward(d_inputs_d, d_weight_d, d_bias_d, d_outputs_d, inputs_d, weight_d, B, T, C, Oc, stream);
	}
	CUDA_CHECK(cudaStreamSynchronize(stream));

	// The kernels accumulate, so the warmup runs have piled up on the grads.
	// Zero again and take exactly one call, otherwise the checksums below would
	// be kWarmup times the value the Python side reports for a single backward.
	d_inputs_d.zero(stream);
	d_weight_d.zero(stream);
	d_bias_d.zero(stream);
	CUDA_CHECK(cudaStreamSynchronize(stream));
	gpt2cuda::BatchMatmulNTBackward(d_inputs_d, d_weight_d, d_bias_d, d_outputs_d, inputs_d, weight_d, B, T, C, Oc, stream);

	// Reference gradient from a single call: the timed loop keeps accumulating
	// on top of it, which is fine for timing but would spoil a later checksum.
	d_inputs_d.to(d_inputs_h, stream);
	d_weight_d.to(d_weight_h, stream);
	d_bias_d.to(d_bias_h, stream);
	CUDA_CHECK(cudaStreamSynchronize(stream));
	const double checksum_d_inputs = Sum(d_inputs_h);
	const double checksum_d_weight = Sum(d_weight_h);

	double last_ms = 0.0;
	for (auto _ : state) {
		CUDA_CHECK(cudaEventRecord(start, stream));
		for (int i = 0; i < kRepeat; ++i) {
			gpt2cuda::BatchMatmulNTBackward(d_inputs_d, d_weight_d, d_bias_d, d_outputs_d, inputs_d, weight_d, B, T, C, Oc, stream);
		}
		CUDA_CHECK(cudaEventRecord(stop, stream));
		CUDA_CHECK(cudaEventSynchronize(stop));

		float ms = 0.f;
		CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
		last_ms = ms / kRepeat;
		state.SetIterationTime(last_ms / 1000.0);
	}

	// Two GEMMs of the same size as the forward pass, plus the bias column sum.
	const double gemms = 4.0 * B * T * C * Oc;
	state.counters["TFLOPs"] = TeraFlops(gemms, last_ms);
	state.counters["sum_dX"] = checksum_d_inputs;
	state.counters["sum_dW"] = checksum_d_weight;

	CUDA_CHECK(cudaEventDestroy(start));
	CUDA_CHECK(cudaEventDestroy(stop));
	CUDA_CHECK(cudaStreamDestroy(stream));
}

// The five matmuls of gpt2-124M at the training config (B=4, T=512, C=768).
// Args are (B, T, C, Oc); the weight is always (Oc, C), the same layout as
// torch's nn.Linear.weight, so matmul_btc.py uses F.linear(x, w, bias).
static void Gpt2Shapes(benchmark::internal::Benchmark *b) {
	b->Args({4, 512, 768, 2304});  // qkv:      C  -> 3C
	b->Args({4, 512, 768, 768});   // att_proj: C  -> C
	b->Args({4, 512, 768, 3072});  // fch:      C  -> 4C
	b->Args({4, 512, 3072, 768});  // fcproj:   4C -> C
	b->Args({4, 512, 768, 50304}); // logits:   C  -> Vp (weight is wte^T)
}

BENCHMARK(BM_MatmulNTForward)->Apply(Gpt2Shapes)->UseManualTime()->Unit(benchmark::kMillisecond);
BENCHMARK(BM_MatmulNTBackward)->Apply(Gpt2Shapes)->UseManualTime()->Unit(benchmark::kMillisecond);
