// LayerNorm benchmark for the CUDA backend, in the same shape as
// benchmarks/flash_attn/flash_attn_h64.cpp.
//
// LayerNorm in gpt2 runs over the channel axis only, so the shape is
// (B*T) rows x C columns with B=4, T=512, C=768 -- 2048 rows of 768 floats.
// The kernel uses eps = 1e-5 (see eplison in gpt2/cuda/layernorm.cu), which is
// also torch's default for F.layer_norm, so layernorm_btc.py can compare
// directly.
#include <benchmark/benchmark.h>

#include "cuda/devvector.cuh"
#include "cuda/error.cuh"
#include "cuda/layernorm.cuh"
#include "cuda/pinvector.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kWarmup = 10;
// LayerNorm is memory bound and only takes ~10-30 us, so take a longer sample.
constexpr int kRepeat = 100;

// Deterministic fill, reproducible from Python (see layernorm_btc.py):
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

// The gradient of layernorm w.r.t. its input is zero-mean per row, so a plain sum
// cancels down to rounding noise. Sum of magnitudes is the useful checksum.
double SumAbs(const gpt2cuda::PinVecf &v) {
	double s = 0.0;
	for (std::size_t i = 0; i < v.size(); ++i) {
		s += std::abs(static_cast<double>(v[i]));
	}
	return s;
}

double GigaBytesPerSecond(double bytes, double ms) {
	return ms > 0.0 ? bytes / (ms * 1e-3) / 1e9 : 0.0;
}

} // namespace

static void BM_LayerNormForward(benchmark::State &state) {
	const int B = static_cast<int>(state.range(0));
	const int T = static_cast<int>(state.range(1));
	const int C = static_cast<int>(state.range(2));
	const std::size_t rows = static_cast<std::size_t>(B) * T;

	gpt2cuda::PinVecf inputs_h(rows * C);
	gpt2cuda::PinVecf gamma_h(C);
	gpt2cuda::PinVecf beta_h(C);
	gpt2cuda::PinVecf outputs_h(rows * C);
	gpt2cuda::PinVecf means_h(rows);
	gpt2cuda::PinVecf rstds_h(rows);
	FillDeterministic(inputs_h);
	FillDeterministic(gamma_h);
	FillDeterministic(beta_h);

	gpt2cuda::DevVecf inputs_d(inputs_h);
	gpt2cuda::DevVecf gamma_d(gamma_h);
	gpt2cuda::DevVecf beta_d(beta_h);
	gpt2cuda::DevVecf outputs_d(rows * C);
	gpt2cuda::DevVecf means_d(rows);
	gpt2cuda::DevVecf rstds_d(rows);

	cudaStream_t stream;
	CUDA_CHECK(cudaStreamCreate(&stream));
	cudaEvent_t start, stop;
	CUDA_CHECK(cudaEventCreate(&start));
	CUDA_CHECK(cudaEventCreate(&stop));

	for (int i = 0; i < kWarmup; ++i) {
		gpt2cuda::BatchLayerNormForward(outputs_d, means_d, rstds_d, inputs_d, gamma_d, beta_d, B, T, C, stream);
	}
	CUDA_CHECK(cudaStreamSynchronize(stream));

	// Reference run outside the timed region, for the Python cross-check.
	outputs_d.to(outputs_h, stream);
	CUDA_CHECK(cudaStreamSynchronize(stream));
	const double checksum = Sum(outputs_h);

	double last_ms = 0.0;
	for (auto _ : state) {
		CUDA_CHECK(cudaEventRecord(start, stream));
		for (int i = 0; i < kRepeat; ++i) {
			gpt2cuda::BatchLayerNormForward(outputs_d, means_d, rstds_d, inputs_d, gamma_d, beta_d, B, T, C, stream);
		}
		CUDA_CHECK(cudaEventRecord(stop, stream));
		CUDA_CHECK(cudaEventSynchronize(stop));

		float ms = 0.f;
		CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
		last_ms = ms / kRepeat;
		state.SetIterationTime(last_ms / 1000.0);
	}

	// read input + write output dominate; gamma/beta and mean/rstd are tiny.
	const double bytes = 2.0 * rows * C * sizeof(float) + 2.0 * C * sizeof(float) + 2.0 * rows * sizeof(float);
	state.counters["GB/s"] = GigaBytesPerSecond(bytes, last_ms);
	state.counters["sum"] = checksum;

	CUDA_CHECK(cudaEventDestroy(start));
	CUDA_CHECK(cudaEventDestroy(stop));
	CUDA_CHECK(cudaStreamDestroy(stream));
}

static void BM_LayerNormBackward(benchmark::State &state) {
	const int B = static_cast<int>(state.range(0));
	const int T = static_cast<int>(state.range(1));
	const int C = static_cast<int>(state.range(2));
	const std::size_t rows = static_cast<std::size_t>(B) * T;

	gpt2cuda::PinVecf inputs_h(rows * C);
	gpt2cuda::PinVecf gamma_h(C);
	gpt2cuda::PinVecf beta_h(C);
	gpt2cuda::PinVecf d_outputs_h(rows * C);
	gpt2cuda::PinVecf means_h(rows);
	gpt2cuda::PinVecf rstds_h(rows);
	gpt2cuda::PinVecf d_inputs_h(rows * C);
	gpt2cuda::PinVecf d_gamma_h(C);
	gpt2cuda::PinVecf d_beta_h(C);
	FillDeterministic(inputs_h);
	FillDeterministic(gamma_h);
	FillDeterministic(beta_h);
	FillDeterministic(d_outputs_h);

	gpt2cuda::DevVecf inputs_d(inputs_h);
	gpt2cuda::DevVecf gamma_d(gamma_h);
	gpt2cuda::DevVecf beta_d(beta_h);
	gpt2cuda::DevVecf d_outputs_d(d_outputs_h);
	gpt2cuda::DevVecf d_inputs_d(d_inputs_h.size());
	gpt2cuda::DevVecf d_gamma_d(C);
	gpt2cuda::DevVecf d_beta_d(C);
	// means/rstds are activations saved by the forward pass and consumed by the
	// backward pass, so they live here rather than being recomputed.
	gpt2cuda::DevVecf means_d(rows);
	gpt2cuda::DevVecf rstds_d(rows);

	cudaStream_t stream;
	CUDA_CHECK(cudaStreamCreate(&stream));
	cudaEvent_t start, stop;
	CUDA_CHECK(cudaEventCreate(&start));
	CUDA_CHECK(cudaEventCreate(&stop));

	// The backward pass needs means/rstds from a forward pass (the trainer keeps
	// them as activations), so run one forward first.
	gpt2cuda::DevVecf outputs_d(rows * C);
	gpt2cuda::BatchLayerNormForward(outputs_d, means_d, rstds_d, inputs_d, gamma_d, beta_d, B, T, C, stream);

	// The kernels accumulate into d_inputs/d_gamma/d_beta (ZeroGrad resets them
	// between training steps), so zero once for the reference run.
	d_inputs_d.zero(stream);
	d_gamma_d.zero(stream);
	d_beta_d.zero(stream);
	CUDA_CHECK(cudaStreamSynchronize(stream));

	for (int i = 0; i < kWarmup; ++i) {
		gpt2cuda::BatchLayerNormBackward(d_inputs_d, d_gamma_d, d_beta_d, d_outputs_d, inputs_d, gamma_d, means_d, rstds_d, B, T, C, stream);
	}
	CUDA_CHECK(cudaStreamSynchronize(stream));

	// The kernels accumulate, so the warmup runs have piled up on the grads.
	// Zero again and take exactly one call, otherwise the checksums below would
	// be kWarmup times the value the Python side reports for a single backward.
	d_inputs_d.zero(stream);
	d_gamma_d.zero(stream);
	d_beta_d.zero(stream);
	CUDA_CHECK(cudaStreamSynchronize(stream));
	gpt2cuda::BatchLayerNormBackward(d_inputs_d, d_gamma_d, d_beta_d, d_outputs_d, inputs_d, gamma_d, means_d, rstds_d, B, T, C, stream);

	d_inputs_d.to(d_inputs_h, stream);
	d_gamma_d.to(d_gamma_h, stream);
	d_beta_d.to(d_beta_h, stream);
	CUDA_CHECK(cudaStreamSynchronize(stream));
	const double checksum_d_inputs = SumAbs(d_inputs_h);
	const double checksum_d_gamma = Sum(d_gamma_h);

	double last_ms = 0.0;
	for (auto _ : state) {
		CUDA_CHECK(cudaEventRecord(start, stream));
		for (int i = 0; i < kRepeat; ++i) {
			gpt2cuda::BatchLayerNormBackward(d_inputs_d, d_gamma_d, d_beta_d, d_outputs_d, inputs_d, gamma_d, means_d, rstds_d, B, T, C, stream);
		}
		CUDA_CHECK(cudaEventRecord(stop, stream));
		CUDA_CHECK(cudaEventSynchronize(stop));

		float ms = 0.f;
		CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
		last_ms = ms / kRepeat;
		state.SetIterationTime(last_ms / 1000.0);
	}

	// d_outputs + inputs are read, d_inputs is written; the rest is negligible.
	const double bytes = 3.0 * rows * C * sizeof(float) + 3.0 * C * sizeof(float) + 2.0 * rows * sizeof(float);
	state.counters["GB/s"] = GigaBytesPerSecond(bytes, last_ms);
	state.counters["abs_dX"] = checksum_d_inputs;
	state.counters["sum_dgamma"] = checksum_d_gamma;

	CUDA_CHECK(cudaEventDestroy(start));
	CUDA_CHECK(cudaEventDestroy(stop));
	CUDA_CHECK(cudaStreamDestroy(stream));
}

// LayerNorm shapes of gpt2-124M: ln1/ln2/lnf all run at C=768.
// Args are (B, T, C).
BENCHMARK(BM_LayerNormForward)
	->Args({4, 512, 768})
	->UseManualTime()
	->Unit(benchmark::kMillisecond);

BENCHMARK(BM_LayerNormBackward)
	->Args({4, 512, 768})
	->UseManualTime()
	->Unit(benchmark::kMillisecond);
