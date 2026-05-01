#include "gpu_enhance.cuh"
#include <cuda_runtime.h>
#include <cstdio>

// CUDA kernel: each thread processes one pixel channel
__global__ void brightnessContrastKernel(
    unsigned char* d_input,
    unsigned char* d_output,
    int width, int height, int channels,
    float alpha, float beta)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height) {
        int idx = (row * width + col) * channels;
        for (int c = 0; c < channels; c++) {
            float val = alpha * static_cast<float>(d_input[idx + c]) + beta;
            // Clamp to [0, 255]
            val = fminf(255.0f, fmaxf(0.0f, val));
            d_output[idx + c] = static_cast<unsigned char>(val);
        }
    }
}

void enhanceGPU(const cv::Mat& input, cv::Mat& output, float alpha, float beta) {
    int width    = input.cols;
    int height   = input.rows;
    int channels = input.channels();
    size_t imgSize = width * height * channels * sizeof(unsigned char);

    unsigned char *d_input = nullptr, *d_output = nullptr;

    // Allocate device memory
    cudaMalloc(&d_input,  imgSize);
    cudaMalloc(&d_output, imgSize);

    // Copy input image to device
    cudaMemcpy(d_input, input.data, imgSize, cudaMemcpyHostToDevice);

    // Configure thread blocks: 16x16 threads per block
    dim3 blockDim(16, 16);
    dim3 gridDim(
        (width  + blockDim.x - 1) / blockDim.x,
        (height + blockDim.y - 1) / blockDim.y
    );

    // Launch kernel
    brightnessContrastKernel<<<gridDim, blockDim>>>(
        d_input, d_output, width, height, channels, alpha, beta
    );

    // Wait for GPU to finish
    cudaDeviceSynchronize();

    // Copy result back to host
    output = cv::Mat(height, width, input.type());
    cudaMemcpy(output.data, d_output, imgSize, cudaMemcpyDeviceToHost);

    // Free device memory
    cudaFree(d_input);
    cudaFree(d_output);
}
