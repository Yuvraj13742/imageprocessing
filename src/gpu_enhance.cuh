#pragma once
#include <opencv2/opencv.hpp>

// Apply brightness and contrast enhancement on GPU (parallel CUDA)
void enhanceGPU(const cv::Mat& input, cv::Mat& output, float alpha, float beta);
