/*
 * Divya Vinaybhai Patel
 * Date: January 25, 2026
 * Purpose: Capture and display live video from webcam with various filters.
 */

#include <opencv2/opencv.hpp>
#include <iostream>
#include <ctime>
#include <chrono>
#include "filter.h"
#include "DA2Network.hpp"

int main(int argc, char* argv[]) {
    cv::VideoCapture* capdev;

    capdev = new cv::VideoCapture(0);
    if (!capdev->isOpened()) {
        printf("Unable to open video device\n");
        return -1;
    }

    cv::Size refS((int)capdev->get(cv::CAP_PROP_FRAME_WIDTH),
        (int)capdev->get(cv::CAP_PROP_FRAME_HEIGHT));
    printf("Expected size: %d x %d\n", refS.width, refS.height);

    cv::namedWindow("Video", 1);

    // EXTENSION: Create trackbars window
    cv::namedWindow("Controls", cv::WINDOW_NORMAL);
    cv::resizeWindow("Controls", 400, 300);

    int quantizeLevels = 10;
    int edgeThreshold = 50;
    int blurIterations = 3;
    int fogDensityInt = 50;

    cv::createTrackbar("Quantize Levels", "Controls", &quantizeLevels, 20);
    cv::createTrackbar("Edge Threshold", "Controls", &edgeThreshold, 150);
    cv::createTrackbar("Blur Iterations", "Controls", &blurIterations, 10);
    cv::createTrackbar("Fog Density", "Controls", &fogDensityInt, 100);

    cv::Mat frame;
    cv::Mat displayFrame;
    cv::Mat sobelX, sobelY;
    cv::Mat grey;
    std::vector<cv::Rect> faces;
    cv::Mat depthMap;

    // Initialize Depth Anything V2
    DA2Network* da_net = nullptr;
    bool depthAvailable = false;

    try {
        printf("Attempting to load Depth Anything V2 network...\n");
        da_net = new DA2Network("model_fp16.onnx");
        depthAvailable = true;
        printf("SUCCESS: Depth network loaded!\n");
    }
    catch (const Ort::Exception& e) {
        printf("WARNING: Depth network not available\n");
        printf("Error: %s\n", e.what());
        depthAvailable = false;
    }
    catch (...) {
        printf("WARNING: Depth network not available\n");
        depthAvailable = false;
    }

    int imageCounter = 0;
    char currentMode = 'n';

    printf("\nControls:\n");
    printf("  'q' - Quit, 's' - Save\n");
    printf("  'g' - Greyscale, 'h' - Custom Grey, 'e' - Sepia\n");
    printf("  'b' - Blur, 'x' - Sobel X, 'y' - Sobel Y, 'm' - Magnitude\n");
    printf("  'l' - Blur/Quantize, 'f' - Face Detection\n");
    if (depthAvailable) {
        printf("  'd' - Depth Map, 'p' - Depth Blur, '4' - Depth Fog\n");
    }
    printf("  '1' - Emboss, '2' - Color Face, '3' - Cartoon\n");
    printf("  'n' - Normal\n");
    printf("EXTENSION: Use trackbars in Controls window!\n\n");

    for (;;) {
        *capdev >> frame;

        if (frame.empty()) {
            printf("Frame is empty\n");
            break;
        }

        // Apply filter based on mode
        if (currentMode == 'g') {
            cv::cvtColor(frame, displayFrame, cv::COLOR_BGR2GRAY);
            cv::cvtColor(displayFrame, displayFrame, cv::COLOR_GRAY2BGR);
        }
        else if (currentMode == 'h') {
            greyscale(frame, displayFrame);
        }
        else if (currentMode == 'e') {
            sepiaTone(frame, displayFrame);
        }
        else if (currentMode == 'b') {
            // TIMING FOR BLUR MODE
            printf("\nTiming blur5x5_2 (optimized separable filters)...\n");

            auto startTime = std::chrono::high_resolution_clock::now();
            blur5x5_2(frame, displayFrame);
            auto endTime = std::chrono::high_resolution_clock::now();

            std::chrono::duration<double> elapsed = endTime - startTime;
            printf("Time per image (2): %.4f seconds\n", elapsed.count());
        }
        else if (currentMode == 'x') {
            sobelX3x3(frame, sobelX);
            cv::convertScaleAbs(sobelX, displayFrame);
        }
        else if (currentMode == 'y') {
            sobelY3x3(frame, sobelY);
            cv::convertScaleAbs(sobelY, displayFrame);
        }
        else if (currentMode == 'm') {
            sobelX3x3(frame, sobelX);
            sobelY3x3(frame, sobelY);
            magnitude(sobelX, sobelY, displayFrame);
        }
        else if (currentMode == 'l') {
            int levels = quantizeLevels < 2 ? 2 : quantizeLevels;
            blurQuantize(frame, displayFrame, levels);
        }
        else if (currentMode == 'f') {
            frame.copyTo(displayFrame);
            cv::cvtColor(frame, grey, cv::COLOR_BGR2GRAY);
            detectFaces(grey, faces);
            drawBoxes(displayFrame, faces);
        }
        else if (currentMode == 'd') {
            if (!depthAvailable) {
                currentMode = 'n';
                frame.copyTo(displayFrame);
            }
            else {
                cv::Mat smallFrame;
                cv::resize(frame, smallFrame, cv::Size(), 0.5, 0.5);

                float scale_factor = 256.0f / smallFrame.rows;
                da_net->set_input(smallFrame, scale_factor);
                da_net->run_network(depthMap, smallFrame.size());
                cv::resize(depthMap, depthMap, frame.size());

                cv::applyColorMap(depthMap, displayFrame, cv::COLORMAP_INFERNO);
            }
        }
        else if (currentMode == 'p') {
            if (!depthAvailable) {
                currentMode = 'n';
                frame.copyTo(displayFrame);
            }
            else {
                cv::Mat smallFrame;
                cv::resize(frame, smallFrame, cv::Size(), 0.5, 0.5);

                float scale_factor = 256.0f / smallFrame.rows;
                da_net->set_input(smallFrame, scale_factor);
                da_net->run_network(depthMap, smallFrame.size());
                cv::resize(depthMap, depthMap, frame.size());

                cv::Mat blurred;
                blur5x5_2(frame, blurred);

                frame.copyTo(displayFrame);

                for (int i = 0; i < frame.rows; i++) {
                    cv::Vec3b* frameRow = frame.ptr<cv::Vec3b>(i);
                    cv::Vec3b* blurRow = blurred.ptr<cv::Vec3b>(i);
                    unsigned char* depthRow = depthMap.ptr<unsigned char>(i);
                    cv::Vec3b* dstRow = displayFrame.ptr<cv::Vec3b>(i);

                    for (int j = 0; j < frame.cols; j++) {
                        float alpha = depthRow[j] / 255.0f;

                        for (int c = 0; c < 3; c++) {
                            dstRow[j][c] = (unsigned char)(alpha * frameRow[j][c] + (1.0f - alpha) * blurRow[j][c]);
                        }
                    }
                }
            }
        }
        else if (currentMode == '1') {
            embossEffect(frame, displayFrame);
        }
        else if (currentMode == '2') {
            cv::cvtColor(frame, grey, cv::COLOR_BGR2GRAY);
            detectFaces(grey, faces);
            colorFaceGreyBackground(frame, displayFrame, faces);
        }
        else if (currentMode == '3') {
            cv::Mat smoothed;
            frame.copyTo(smoothed);

            int iterations = blurIterations < 1 ? 1 : (blurIterations > 10 ? 10 : blurIterations);
            for (int iter = 0; iter < iterations; iter++) {
                blur5x5_2(smoothed, smoothed);
            }

            cv::Mat quantized;
            int levels = quantizeLevels < 2 ? 2 : quantizeLevels;
            blurQuantize(smoothed, quantized, levels);

            cv::Mat sx, sy, edges;
            sobelX3x3(frame, sx);
            sobelY3x3(frame, sy);
            magnitude(sx, sy, edges);

            cv::Mat edgesGrey;
            cv::cvtColor(edges, edgesGrey, cv::COLOR_BGR2GRAY);

            cv::Mat edgeMask;
            int threshold = edgeThreshold;
            cv::threshold(edgesGrey, edgeMask, threshold, 255, cv::THRESH_BINARY);

            displayFrame.create(frame.size(), frame.type());
            quantized.copyTo(displayFrame);

            for (int i = 0; i < displayFrame.rows; i++) {
                unsigned char* maskRow = edgeMask.ptr<unsigned char>(i);
                cv::Vec3b* dstRow = displayFrame.ptr<cv::Vec3b>(i);

                for (int j = 0; j < displayFrame.cols; j++) {
                    if (maskRow[j] > 128) {
                        dstRow[j][0] = 0;
                        dstRow[j][1] = 0;
                        dstRow[j][2] = 0;
                    }
                }
            }
        }
        else if (currentMode == '4') {
            if (!depthAvailable) {
                currentMode = 'n';
                frame.copyTo(displayFrame);
            }
            else {
                cv::Mat smallFrame;
                cv::resize(frame, smallFrame, cv::Size(), 0.5, 0.5);

                float scale_factor = 256.0f / smallFrame.rows;
                da_net->set_input(smallFrame, scale_factor);
                da_net->run_network(depthMap, smallFrame.size());
                cv::resize(depthMap, depthMap, frame.size());

                float fogDensity = fogDensityInt / 100.0f;
                cv::Vec3b fogColor(220, 220, 230);
                depthFog(frame, depthMap, displayFrame, fogDensity, fogColor);
            }
        }
        else {
            displayFrame = frame.clone();
        }

        cv::imshow("Video", displayFrame);

        char key = cv::waitKey(10);

        if (key == 'q' || key == 'Q') {
            printf("Quitting...\n");
            break;
        }
        else if (key == 's' || key == 'S') {
            char filename[256];
            sprintf(filename, "frame_%03d.jpg", imageCounter++);
            cv::imwrite(filename, displayFrame);
            printf("Image saved as %s\n", filename);
        }
        else if (key == 'g' || key == 'G') {
            currentMode = 'g';
            printf("Mode: OpenCV Greyscale\n");
        }
        else if (key == 'h' || key == 'H') {
            currentMode = 'h';
            printf("Mode: Custom Greyscale\n");
        }
        else if (key == 'n' || key == 'N') {
            currentMode = 'n';
            printf("Mode: Normal\n");
        }
        else if (key == 'e' || key == 'E') {
            currentMode = 'e';
            printf("Mode: Sepia Tone\n");
        }
        else if (key == 'b' || key == 'B') {
            currentMode = 'b';
            printf("Mode: Blur (5x5 Gaussian) - Timing enabled\n");
        }
        else if (key == 'x' || key == 'X') {
            currentMode = 'x';
            printf("Mode: Sobel X\n");
        }
        else if (key == 'y' || key == 'Y') {
            currentMode = 'y';
            printf("Mode: Sobel Y\n");
        }
        else if (key == 'm' || key == 'M') {
            currentMode = 'm';
            printf("Mode: Gradient Magnitude\n");
        }
        else if (key == 'l' || key == 'L') {
            currentMode = 'l';
            printf("Mode: Blur/Quantize (use trackbar)\n");
        }
        else if (key == 'f' || key == 'F') {
            currentMode = 'f';
            printf("Mode: Face Detection\n");
        }
        else if (key == 'd' || key == 'D') {
            if (depthAvailable) {
                currentMode = 'd';
                printf("Mode: Depth Map\n");
            }
        }
        else if (key == 'p' || key == 'P') {
            if (depthAvailable) {
                currentMode = 'p';
                printf("Mode: Depth Background Blur\n");
            }
        }
        else if (key == '1') {
            currentMode = '1';
            printf("Mode: Emboss Effect\n");
        }
        else if (key == '2') {
            currentMode = '2';
            printf("Mode: Color Face Grey Background\n");
        }
        else if (key == '3') {
            currentMode = '3';
            printf("Mode: Cartoon Effect (use trackbars)\n");
        }
        else if (key == '4') {
            if (depthAvailable) {
                currentMode = '4';
                printf("Mode: Depth Fog (use trackbar)\n");
            }
        }
    }

    delete capdev;
    if (da_net != nullptr) {
        delete da_net;
    }
    cv::destroyAllWindows();

    return 0;
}