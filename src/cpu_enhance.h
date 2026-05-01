#pragma once
#include <opencv2/opencv.hpp>

// Apply brightness and contrast enhancement on CPU (sequential)
// alpha: contrast factor, beta: brightness offset
void enhanceCPU(const cv::Mat& input, cv::Mat& output, float alpha, float beta);
