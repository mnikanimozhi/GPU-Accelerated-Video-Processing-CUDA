
#include "video_processing.h"
#include <cuda_runtime.h>

__global__ void grayscaleKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height)
    {
        int index = (y * width + x) * channels;

        unsigned char b = input[index];
        unsigned char g = input[index + 1];
        unsigned char r = input[index + 2];

        unsigned char gray =
            (unsigned char)(0.114f * b + 0.587f * g + 0.299f * r);

        output[y * width + x] = gray;
    }
}

void gpuGrayscale(const cv::Mat& input, cv::Mat& output)
{
    int width = input.cols;
    int height = input.rows;
    int channels = input.channels();

    output.create(height, width, CV_8UC1);

    unsigned char *d_input, *d_output;

    size_t inputSize = width * height * channels;
    size_t outputSize = width * height;

    cudaMalloc(&d_input, inputSize);
    cudaMalloc(&d_output, outputSize);

    cudaMemcpy(d_input, input.data, inputSize, cudaMemcpyHostToDevice);

    dim3 threads(16, 16);
    dim3 blocks((width + 15) / 16, (height + 15) / 16);

    grayscaleKernel<<<blocks, threads>>>(
        d_input, d_output, width, height, channels);

    cudaDeviceSynchronize();

    cudaMemcpy(output.data, d_output, outputSize, cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);
}

