#include <cuda_runtime.h>
#include <chrono>
#include <iostream>

// CPU Timer using std::chrono
double getCPUTime_ms(std::chrono::high_resolution_clock::time_point start,
                     std::chrono::high_resolution_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// GPU Timer using CUDA Events
float getGPUTime_ms(cudaEvent_t start, cudaEvent_t stop) {
    float elapsed = 0;
    cudaEventElapsedTime(&elapsed, start, stop);
    return elapsed;
}
