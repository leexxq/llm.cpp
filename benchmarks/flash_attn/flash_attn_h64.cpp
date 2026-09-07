#include <benchmark/benchmark.h>
#include "cuda/attention.cuh"
#include <cuda_runtime.h>
#include "cuda/devvector.cuh"
#include "cuda/pinvector.cuh"

static void BM_FLASH_ATT_64(benchmark::State& state)
{
    // -------------------------
    // setup
    // -------------------------
    size_t B = state.range(0);
    size_t T = state.range(1);
    size_t NH = state.range(2);
    size_t C = 64 * NH;
    size_t C3 = 3 * C;

    gpt2cuda::PinVecf inputs_h(B*T*C3);
    gpt2cuda::PinVecf  logsum_h(B*T*NH);
    gpt2cuda::PinVecf  outputs_h(B*T*C);

    for (int j = 0; j < inputs_h.size(); ++j) {
        inputs_h[j] = static_cast<float>( 2*(rand() / double(RAND_MAX)) - 1 );
    }

    gpt2cuda::DevVecf inputs_d(inputs_h);
    gpt2cuda::DevVecf logsum_d(logsum_h);
    gpt2cuda::DevVecf outputs_d(outputs_h);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);


    // -------------------------
    // warmup
    // -------------------------
    int warmup_iter = 10;

    for (int i = 0; i < warmup_iter; ++i) {
        gpt2cuda::BatchCausalAttentionForward(outputs_d,logsum_d, inputs_d,B,T,C3,NH,stream);
    }

    cudaStreamSynchronize(stream);


    // -------------------------
    // benchmark
    // -------------------------

    constexpr int repeat = 1;

    for (auto _ : state) {

        cudaEventRecord(start, stream);


        for (int i = 0; i < repeat; ++i) {
            // CUTLASS kernel
            gpt2cuda::BatchCausalAttentionForward(outputs_d,logsum_d, inputs_d,B,T,C3,NH,stream);
        }

        cudaEventRecord(stop, stream);

        cudaEventSynchronize(stop);

        float ms;
        cudaEventElapsedTime(&ms, start, stop);

        state.SetIterationTime(ms/1000.0/repeat);
    }


    // -------------------------
    // cleanup
    // -------------------------

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaStreamDestroy(stream);

}

BENCHMARK(BM_FLASH_ATT_64)
    ->Args({4,512,12})
    // ->Args({8,1024,12})
    // ->Args({64,2048,12})
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond);