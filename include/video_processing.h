
#ifndef VIDEO_PROCESSING_H_
#define VIDEO_PROCESSING_H_

#include <opencv2/opencv.hpp>

// CPU processing functions
void cpuGrayscale(const cv::Mat& input, cv::Mat& output);

// GPU processing functions
void gpuGrayscale(const cv::Mat& input, cv::Mat& output);

#endif  // VIDEO_PROCESSING_H_

