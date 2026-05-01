#include <iostream>
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <chrono>

#include "cpu_enhance.h"
#include "gpu_enhance.cuh"

int main(int argc, char* argv[]) {
    // --- Load Input Image ---
    std::string inputPath = (argc > 1) ? argv[1] : "images/input.jpg";
    cv::Mat inputImage = cv::imread(inputPath, cv::IMREAD_COLOR);

    if (inputImage.empty()) {
        std::cerr << "Error: Cannot load image from " << inputPath << std::endl;
        return -1;
    }

    std::cout << "=====================================" << std::endl;
    std::cout << " CUDA Image Enhancement Performance  " << std::endl;
    std::cout << "=====================================" << std::endl;
    std::cout << "Image Size : " << inputImage.cols << " x " << inputImage.rows << std::endl;
    std::cout << "Channels   : " << inputImage.channels() << std::endl;
    std::cout << "Total Pixels: " << inputImage.cols * inputImage.rows << std::endl;
    std::cout << "-------------------------------------" << std::endl;

    // Enhancement parameters
    float alpha = 1.5f;  // Contrast (>1 = more contrast)
    float beta  = 50.0f; // Brightness (positive = brighter)

    cv::Mat cpuOutput, gpuOutput;

    // --- CPU Execution ---
    auto cpuStart = std::chrono::high_resolution_clock::now();
    enhanceCPU(inputImage, cpuOutput, alpha, beta);
    auto cpuEnd = std::chrono::high_resolution_clock::now();

    double cpuTime = std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();
    std::cout << "CPU Time   : " << cpuTime << " ms" << std::endl;

    // --- GPU Execution ---
    cudaEvent_t gpuStart, gpuStop;
    cudaEventCreate(&gpuStart);
    cudaEventCreate(&gpuStop);

    cudaEventRecord(gpuStart);
    enhanceGPU(inputImage, gpuOutput, alpha, beta);
    cudaEventRecord(gpuStop);
    cudaEventSynchronize(gpuStop);

    float gpuTime = 0;
    cudaEventElapsedTime(&gpuTime, gpuStart, gpuStop);
    std::cout << "GPU Time   : " << gpuTime << " ms" << std::endl;

    // --- Performance Analysis ---
    float speedup = cpuTime / gpuTime;
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Speedup    : " << speedup << "x" << std::endl;

    // --- Verify Output Accuracy ---
    cv::Mat diff;
    cv::absdiff(cpuOutput, gpuOutput, diff);
    double maxDiff = *std::max_element(diff.begin<uchar>(), diff.end<uchar>());
    std::cout << "Max Pixel Diff (CPU vs GPU): " << maxDiff << std::endl;

    // --- Save Outputs ---
    cv::imwrite("images/output_cpu.jpg", cpuOutput);
    cv::imwrite("images/output_gpu.jpg", gpuOutput);
    std::cout << "-------------------------------------" << std::endl;
    std::cout << "Output saved to images/output_cpu.jpg and images/output_gpu.jpg" << std::endl;

    // Cleanup
    cudaEventDestroy(gpuStart);
    cudaEventDestroy(gpuStop);

    return 0;
}
