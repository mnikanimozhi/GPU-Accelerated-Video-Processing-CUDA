
#include "video_processing.h"

void cpuGrayscale(const cv::Mat& input, cv::Mat& output)
{
    cv::cvtColor(input, output, cv::COLOR_BGR2GRAY);
}

