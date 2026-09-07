if(ENABLE_CUDA)

    include(FetchContent)
    # Declare Google Benchmark dependency
    FetchContent_Declare(
    googlebenchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG        v1.9.0 # Replace with the latest release version
    )

    # Disable building benchmark's internal tests and tooling to save time
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)

    # Make the library available
    FetchContent_MakeAvailable(googlebenchmark)

    aux_source_directory(flash_attn BENCH_CUDA_SOURCES)
    

    add_executable(
        benchcuda
        EXCLUDE_FROM_ALL
        ${BENCH_CUDA_SOURCES}
    )

    target_include_directories(
        benchcuda
        PRIVATE
        ../gpt2/
    )

    target_link_libraries(
        benchcuda
        PRIVATE
        gpt2cuda
        PRIVATE
        benchmark::benchmark_main
    )

    message(STATUS "========== BENCH_CUDA_SRC ==========")
    foreach(file ${BENCH_FLASH_ATTN_SOURCES})
    message(STATUS "  ${file}")
    endforeach()
    message(STATUS "==================================")

endif()