#include "cpu_enhance.h"
#include <algorithm>

void enhanceCPU(const cv::Mat& input, cv::Mat& output, float alpha, float beta) {
    output = cv::Mat(input.rows, input.cols, input.type());

    for (int i = 0; i < input.rows; i++) {
        for (int j = 0; j < input.cols; j++) {
            for (int c = 0; c < input.channels(); c++) {
                float pixel = static_cast<float>(input.at<cv::Vec3b>(i, j)[c]);
                float enhanced = alpha * pixel + beta;
                // Clamp to [0, 255]
                enhanced = std::min(255.0f, std::max(0.0f, enhanced));
                output.at<cv::Vec3b>(i, j)[c] = static_cast<unsigned char>(enhanced);
            }
        }
    }
}
