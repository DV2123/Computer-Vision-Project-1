/*
 * Divya Vinaybhai Patel
 * Date: January 25, 2026
 * Purpose: Implementation of image filtering functions.
 *          Contains custom implementations of various image processing filters.
 */

#include "filter.h"
#include <opencv2/opencv.hpp>
#include <cmath>

 /*
  * Custom greyscale conversion using simple average method.
  */
int greyscale(cv::Mat& src, cv::Mat& dst) {
    dst.create(src.size(), src.type());

    for (int i = 0; i < src.rows; i++) {
        cv::Vec3b* srcPtr = src.ptr<cv::Vec3b>(i);
        cv::Vec3b* dstPtr = dst.ptr<cv::Vec3b>(i);

        for (int j = 0; j < src.cols; j++) {
            unsigned char blue = srcPtr[j][0];
            unsigned char green = srcPtr[j][1];
            unsigned char red = srcPtr[j][2];
            unsigned char grey = (blue + green + red) / 3;

            dstPtr[j][0] = grey;
            dstPtr[j][1] = grey;
            dstPtr[j][2] = grey;
        }
    }

    return 0;
}

/*
 * Applies sepia tone filter for an antique photo effect.
 */
int sepiaTone(cv::Mat& src, cv::Mat& dst) {
    dst.create(src.size(), src.type());

    for (int i = 0; i < src.rows; i++) {
        cv::Vec3b* srcPtr = src.ptr<cv::Vec3b>(i);
        cv::Vec3b* dstPtr = dst.ptr<cv::Vec3b>(i);

        for (int j = 0; j < src.cols; j++) {
            unsigned char origBlue = srcPtr[j][0];
            unsigned char origGreen = srcPtr[j][1];
            unsigned char origRed = srcPtr[j][2];

            float newBlue = 0.272f * origRed + 0.534f * origGreen + 0.131f * origBlue;
            float newGreen = 0.349f * origRed + 0.686f * origGreen + 0.168f * origBlue;
            float newRed = 0.393f * origRed + 0.769f * origGreen + 0.189f * origBlue;

            if (newBlue > 255.0f) newBlue = 255.0f;
            if (newGreen > 255.0f) newGreen = 255.0f;
            if (newRed > 255.0f) newRed = 255.0f;

            dstPtr[j][0] = (unsigned char)newBlue;
            dstPtr[j][1] = (unsigned char)newGreen;
            dstPtr[j][2] = (unsigned char)newRed;
        }
    }

    return 0;
}

/*
 * Naive 5x5 Gaussian blur implementation.
 */
int blur5x5_1(cv::Mat& src, cv::Mat& dst) {
    src.copyTo(dst);

    int kernel[5][5] = {
        {1,  2,  4,  2,  1},
        {2,  4,  8,  4,  2},
        {4,  8, 16,  8,  4},
        {2,  4,  8,  4,  2},
        {1,  2,  4,  2,  1}
    };

    for (int i = 2; i < src.rows - 2; i++) {
        for (int j = 2; j < src.cols - 2; j++) {
            int sumBlue = 0, sumGreen = 0, sumRed = 0;

            for (int ki = -2; ki <= 2; ki++) {
                for (int kj = -2; kj <= 2; kj++) {
                    cv::Vec3b pixel = src.at<cv::Vec3b>(i + ki, j + kj);
                    int weight = kernel[ki + 2][kj + 2];

                    sumBlue += pixel[0] * weight;
                    sumGreen += pixel[1] * weight;
                    sumRed += pixel[2] * weight;
                }
            }

            dst.at<cv::Vec3b>(i, j)[0] = sumBlue >> 8;
            dst.at<cv::Vec3b>(i, j)[1] = sumGreen >> 8;
            dst.at<cv::Vec3b>(i, j)[2] = sumRed >> 8;
        }
    }

    return 0;
}

/*
 * Optimized 5x5 Gaussian blur using separable filters.
 */
int blur5x5_2(cv::Mat& src, cv::Mat& dst) {
    cv::Mat temp;
    src.copyTo(temp);

    int filter[5] = { 1, 2, 4, 2, 1 };

    // PASS 1: Horizontal
    for (int i = 0; i < src.rows; i++) {
        cv::Vec3b* srcRow = src.ptr<cv::Vec3b>(i);
        cv::Vec3b* tempRow = temp.ptr<cv::Vec3b>(i);

        for (int j = 2; j < src.cols - 2; j++) {
            int sumBlue = 0, sumGreen = 0, sumRed = 0;

            for (int k = -2; k <= 2; k++) {
                sumBlue += srcRow[j + k][0] * filter[k + 2];
                sumGreen += srcRow[j + k][1] * filter[k + 2];
                sumRed += srcRow[j + k][2] * filter[k + 2];
            }

            tempRow[j][0] = sumBlue >> 4;
            tempRow[j][1] = sumGreen >> 4;
            tempRow[j][2] = sumRed >> 4;
        }
    }

    temp.copyTo(dst);

    // PASS 2: Vertical
    for (int i = 2; i < temp.rows - 2; i++) {
        cv::Vec3b* dstRow = dst.ptr<cv::Vec3b>(i);

        for (int j = 0; j < temp.cols; j++) {
            int sumBlue = 0, sumGreen = 0, sumRed = 0;

            for (int k = -2; k <= 2; k++) {
                cv::Vec3b* tempRow = temp.ptr<cv::Vec3b>(i + k);
                sumBlue += tempRow[j][0] * filter[k + 2];
                sumGreen += tempRow[j][1] * filter[k + 2];
                sumRed += tempRow[j][2] * filter[k + 2];
            }

            dstRow[j][0] = sumBlue >> 4;
            dstRow[j][1] = sumGreen >> 4;
            dstRow[j][2] = sumRed >> 4;
        }
    }

    return 0;
}

/*
 * Sobel X filter for detecting vertical edges.
 */
int sobelX3x3(cv::Mat& src, cv::Mat& dst) {
    dst.create(src.size(), CV_16SC3);

    cv::Mat temp;
    temp.create(src.size(), CV_16SC3);

    // PASS 1: Horizontal [-1 0 1]
    for (int i = 0; i < src.rows; i++) {
        cv::Vec3b* srcRow = src.ptr<cv::Vec3b>(i);
        cv::Vec3s* tempRow = temp.ptr<cv::Vec3s>(i);

        tempRow[0][0] = 0;
        tempRow[0][1] = 0;
        tempRow[0][2] = 0;

        for (int j = 1; j < src.cols - 1; j++) {
            for (int c = 0; c < 3; c++) {
                tempRow[j][c] = -1 * srcRow[j - 1][c] + 0 * srcRow[j][c] + 1 * srcRow[j + 1][c];
            }
        }

        tempRow[src.cols - 1][0] = 0;
        tempRow[src.cols - 1][1] = 0;
        tempRow[src.cols - 1][2] = 0;
    }

    // PASS 2: Vertical [1 2 1]
    cv::Vec3s* dstRow = dst.ptr<cv::Vec3s>(0);
    for (int j = 0; j < src.cols; j++) {
        dstRow[j][0] = 0;
        dstRow[j][1] = 0;
        dstRow[j][2] = 0;
    }

    for (int i = 1; i < temp.rows - 1; i++) {
        cv::Vec3s* dstRow = dst.ptr<cv::Vec3s>(i);

        for (int j = 0; j < temp.cols; j++) {
            cv::Vec3s* tempRowPrev = temp.ptr<cv::Vec3s>(i - 1);
            cv::Vec3s* tempRowCurr = temp.ptr<cv::Vec3s>(i);
            cv::Vec3s* tempRowNext = temp.ptr<cv::Vec3s>(i + 1);

            for (int c = 0; c < 3; c++) {
                dstRow[j][c] = 1 * tempRowPrev[j][c] + 2 * tempRowCurr[j][c] + 1 * tempRowNext[j][c];
                dstRow[j][c] = dstRow[j][c] / 4;
            }
        }
    }

    dstRow = dst.ptr<cv::Vec3s>(dst.rows - 1);
    for (int j = 0; j < src.cols; j++) {
        dstRow[j][0] = 0;
        dstRow[j][1] = 0;
        dstRow[j][2] = 0;
    }

    return 0;
}

/*
 * Sobel Y filter for detecting horizontal edges.
 */
int sobelY3x3(cv::Mat& src, cv::Mat& dst) {
    dst.create(src.size(), CV_16SC3);

    cv::Mat temp;
    temp.create(src.size(), CV_16SC3);

    // PASS 1: Horizontal [1 2 1]
    for (int i = 0; i < src.rows; i++) {
        cv::Vec3b* srcRow = src.ptr<cv::Vec3b>(i);
        cv::Vec3s* tempRow = temp.ptr<cv::Vec3s>(i);

        tempRow[0][0] = 0;
        tempRow[0][1] = 0;
        tempRow[0][2] = 0;

        for (int j = 1; j < src.cols - 1; j++) {
            for (int c = 0; c < 3; c++) {
                tempRow[j][c] = 1 * srcRow[j - 1][c] + 2 * srcRow[j][c] + 1 * srcRow[j + 1][c];
                tempRow[j][c] = tempRow[j][c] / 4;
            }
        }

        tempRow[src.cols - 1][0] = 0;
        tempRow[src.cols - 1][1] = 0;
        tempRow[src.cols - 1][2] = 0;
    }

    // PASS 2: Vertical [-1 0 1]
    cv::Vec3s* dstRow = dst.ptr<cv::Vec3s>(0);
    for (int j = 0; j < src.cols; j++) {
        dstRow[j][0] = 0;
        dstRow[j][1] = 0;
        dstRow[j][2] = 0;
    }

    for (int i = 1; i < temp.rows - 1; i++) {
        cv::Vec3s* dstRow = dst.ptr<cv::Vec3s>(i);

        for (int j = 0; j < temp.cols; j++) {
            cv::Vec3s* tempRowPrev = temp.ptr<cv::Vec3s>(i - 1);
            cv::Vec3s* tempRowNext = temp.ptr<cv::Vec3s>(i + 1);

            for (int c = 0; c < 3; c++) {
                dstRow[j][c] = -1 * tempRowPrev[j][c] + 0 + 1 * tempRowNext[j][c];
            }
        }
    }

    dstRow = dst.ptr<cv::Vec3s>(dst.rows - 1);
    for (int j = 0; j < src.cols; j++) {
        dstRow[j][0] = 0;
        dstRow[j][1] = 0;
        dstRow[j][2] = 0;
    }

    return 0;
}

/*
 * Computes gradient magnitude from Sobel X and Y outputs.
 */
int magnitude(cv::Mat& sx, cv::Mat& sy, cv::Mat& dst) {
    if (sx.size() != sy.size() || sx.type() != sy.type()) {
        printf("Error: sx and sy must have same size and type\n");
        return -1;
    }

    dst.create(sx.size(), CV_8UC3);

    for (int i = 0; i < sx.rows; i++) {
        cv::Vec3s* sxRow = sx.ptr<cv::Vec3s>(i);
        cv::Vec3s* syRow = sy.ptr<cv::Vec3s>(i);
        cv::Vec3b* dstRow = dst.ptr<cv::Vec3b>(i);

        for (int j = 0; j < sx.cols; j++) {
            for (int c = 0; c < 3; c++) {
                short gx = sxRow[j][c];
                short gy = syRow[j][c];

                float mag = sqrt((float)(gx * gx + gy * gy));

                if (mag > 255.0f) {
                    mag = 255.0f;
                }

                dstRow[j][c] = (unsigned char)mag;
            }
        }
    }

    return 0;
}

/*
 * Blurs and quantizes an image.
 */
int blurQuantize(cv::Mat& src, cv::Mat& dst, int levels) {
    cv::Mat blurred;
    blur5x5_2(src, blurred);

    dst.create(src.size(), src.type());

    int bucketSize = 255 / levels;

    for (int i = 0; i < blurred.rows; i++) {
        cv::Vec3b* blurRow = blurred.ptr<cv::Vec3b>(i);
        cv::Vec3b* dstRow = dst.ptr<cv::Vec3b>(i);

        for (int j = 0; j < blurred.cols; j++) {
            for (int c = 0; c < 3; c++) {
                int value = blurRow[j][c];
                int temp = value / bucketSize;
                int quantized = temp * bucketSize;
                dstRow[j][c] = (unsigned char)quantized;
            }
        }
    }

    return 0;
}

/*
 * TASK 12 - EFFECT 1: Emboss Effect
 */
int embossEffect(cv::Mat& src, cv::Mat& dst) {
    cv::Mat sx, sy;
    sobelX3x3(src, sx);
    sobelY3x3(src, sy);

    dst.create(src.size(), CV_8UC3);

    const float lightX = 0.7071f;
    const float lightY = 0.7071f;

    for (int i = 0; i < src.rows; i++) {
        cv::Vec3s* sxRow = sx.ptr<cv::Vec3s>(i);
        cv::Vec3s* syRow = sy.ptr<cv::Vec3s>(i);
        cv::Vec3b* dstRow = dst.ptr<cv::Vec3b>(i);

        for (int j = 0; j < src.cols; j++) {
            for (int c = 0; c < 3; c++) {
                float gx = (float)sxRow[j][c];
                float gy = (float)syRow[j][c];

                float dotProduct = gx * lightX + gy * lightY;
                float value = dotProduct / 4.0f + 128.0f;

                if (value < 0.0f) value = 0.0f;
                if (value > 255.0f) value = 255.0f;

                dstRow[j][c] = (unsigned char)value;
            }
        }
    }

    return 0;
}

/*
 * TASK 12 - EFFECT 2: Color Face, Grey Background
 */
int colorFaceGreyBackground(cv::Mat& src, cv::Mat& dst, std::vector<cv::Rect>& faces) {
    cv::Mat greyImage;
    cv::cvtColor(src, greyImage, cv::COLOR_BGR2GRAY);
    cv::cvtColor(greyImage, dst, cv::COLOR_GRAY2BGR);

    if (faces.size() == 0) {
        return 0;
    }

    for (size_t i = 0; i < faces.size(); i++) {
        cv::Rect face = faces[i];

        if (face.x < 0) face.x = 0;
        if (face.y < 0) face.y = 0;
        if (face.x + face.width > src.cols) face.width = src.cols - face.x;
        if (face.y + face.height > src.rows) face.height = src.rows - face.y;

        cv::Mat colorRegion = src(face);
        cv::Mat dstRegion = dst(face);
        colorRegion.copyTo(dstRegion);
    }

    return 0;
}

/*
 * TASK 12 - EFFECT 3: Cartoon Effect
 */
int cartoonEffect(cv::Mat& src, cv::Mat& dst) {
    cv::Mat smoothed;
    src.copyTo(smoothed);

    for (int i = 0; i < 3; i++) {
        blur5x5_2(smoothed, smoothed);
    }

    cv::Mat quantized;
    blurQuantize(smoothed, quantized, 8);

    cv::Mat sx, sy, edges;
    sobelX3x3(src, sx);
    sobelY3x3(src, sy);
    magnitude(sx, sy, edges);

    cv::Mat edgesGrey;
    cv::cvtColor(edges, edgesGrey, cv::COLOR_BGR2GRAY);

    // Use higher threshold to detect only strong edges
    cv::Mat edgeMask;
    cv::threshold(edgesGrey, edgeMask, 80, 255, cv::THRESH_BINARY);

    dst.create(src.size(), src.type());
    quantized.copyTo(dst);

    for (int i = 0; i < dst.rows; i++) {
        unsigned char* maskRow = edgeMask.ptr<unsigned char>(i);
        cv::Vec3b* dstRow = dst.ptr<cv::Vec3b>(i);

        for (int j = 0; j < dst.cols; j++) {
            // Only draw edges where mask is white (strong edges)
            if (maskRow[j] > 128) {
                dstRow[j][0] = 0;
                dstRow[j][1] = 0;
                dstRow[j][2] = 0;
            }
        }
    }

    return 0;
}

/*
 * EXTENSION - Depth-based Fog Effect
 */
int depthFog(cv::Mat& src, cv::Mat& depthMap, cv::Mat& dst,
    float fogDensity, cv::Vec3b fogColor) {

    dst.create(src.size(), src.type());

    for (int i = 0; i < src.rows; i++) {
        cv::Vec3b* srcRow = src.ptr<cv::Vec3b>(i);
        unsigned char* depthRow = depthMap.ptr<unsigned char>(i);
        cv::Vec3b* dstRow = dst.ptr<cv::Vec3b>(i);

        for (int j = 0; j < src.cols; j++) {
            float depth = depthRow[j] / 255.0f;
            float distance = 1.0f - depth;
            float fogAmount = 1.0f - exp(-fogDensity * 5.0f * distance);

            if (fogAmount < 0.0f) fogAmount = 0.0f;
            if (fogAmount > 1.0f) fogAmount = 1.0f;

            for (int c = 0; c < 3; c++) {
                float originalColor = (float)srcRow[j][c];
                float fog = (float)fogColor[c];
                float result = (1.0f - fogAmount) * originalColor + fogAmount * fog;
                dstRow[j][c] = (unsigned char)result;
            }
        }
    }

    return 0;
}