
#include "video_processing.h"
#include <iostream>

int main()
{
    cv::VideoCapture cap("dataset/input_videos/sample_video.mp4");

    if (!cap.isOpened())
    {
        std::cerr << "Error: Cannot open input video!" << std::endl;
        return -1;
    }

    cv::Mat frame, cpuOutput, gpuOutput;

    if (cap.read(frame))
    {
        cpuGrayscale(frame, cpuOutput);
        gpuGrayscale(frame, gpuOutput);

        cv::imwrite("output/cpu_grayscale.jpg", cpuOutput);
        cv::imwrite("output/gpu_grayscale.jpg", gpuOutput);

        std::cout << "CPU and GPU grayscale processing completed!"
                  << std::endl;
    }

    cap.release();

    return 0;
}

