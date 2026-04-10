/*
  Divya Vinaybhai Patel
  Date: January 25, 2026

  Modified from Bruce A. Maxwell's timeBlur.cpp
  Windows-compatible version using chrono instead of sys/time.h

  Purpose: Time the performance of blur5x5_1 vs blur5x5_2
  Program takes a path to an image on the command line
*/

#include <cstdio>
#include <cstring>
#include <cmath>
#include <chrono>
#include <opencv2/opencv.hpp>
#include "filter.h"

// returns a double which gives time in seconds
double getTime() {
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    return std::chrono::duration<double>(duration).count();
}

// argc is # of command line parameters (including program name), argv is the array of strings
// This executable is expecting the name of an image on the command line.

int main(int argc, char* argv[]) {
    cv::Mat src; // define a Mat data type (matrix/image), allocates a header, image data is null
    cv::Mat dst; // cv::Mat to hold the output of the process
    char filename[256]; // a string for the filename

    // usage: checking if the user provided a filename
    if (argc < 2) {
        printf("Usage %s <image filename>\n", argv[0]);
        exit(-1);
    }
    strcpy(filename, argv[1]); // copying 2nd command line argument to filename variable

    // read the image
    src = cv::imread(filename); // allocating the image data
    // test if the read was successful
    if (src.data == NULL) {  // src.data is the reference to the image data
        printf("Unable to read image %s\n", filename);
        exit(-1);
    }

    printf("Image loaded: %d x %d\n", src.cols, src.rows);

    const int Ntimes = 10;

    //////////////////////////////
    // set up the timing for version 1
    printf("\nTiming blur5x5_1 (naive implementation)...\n");
    double startTime = getTime();

    // execute the filter on the original image a couple of times
    for (int i = 0; i < Ntimes; i++) {
        blur5x5_1(src, dst);
    }

    // end the timing
    double endTime = getTime();

    // compute the time per image
    double difference = (endTime - startTime) / Ntimes;

    // print the results
    printf("Time per image (1): %.4lf seconds\n", difference);

    // Save the result from method 1
    cv::imwrite("blur_method1.jpg", dst);

    //////////////////////////////
    // set up the timing for version 2
    printf("\nTiming blur5x5_2 (optimized separable filters)...\n");
    startTime = getTime();

    // execute the filter on the original image a couple of times
    for (int i = 0; i < Ntimes; i++) {
        blur5x5_2(src, dst);
    }

    // end the timing
    endTime = getTime();

    // compute the time per image
    difference = (endTime - startTime) / Ntimes;

    // print the results
    printf("Time per image (2): %.4lf seconds\n", difference);

    // Save the result from method 2
    cv::imwrite("blur_method2.jpg", dst);

    printf("\nImages saved: blur_method1.jpg, blur_method2.jpg\n");

    // Display results
    cv::namedWindow("Original", cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Blurred (5x5 Gaussian)", cv::WINDOW_AUTOSIZE);

    cv::imshow("Original", src);
    cv::imshow("Blurred (5x5 Gaussian)", dst);

    printf("\nPress any key in the image window to exit...\n");
    cv::waitKey(0);
    cv::destroyAllWindows();

    // terminate the program
    printf("Terminating\n");

    return(0);
}