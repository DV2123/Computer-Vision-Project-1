/*
 * Divya Vinaybhai Patel
 * Date: January 25, 2026
 * Purpose: Header file for image filtering functions.
 *          Contains function prototypes for various image manipulation operations.
 */

#ifndef FILTER_H
#define FILTER_H

#include <opencv2/opencv.hpp>
#include <vector>
#include "faceDetect.h"  // Include face detection functions

 /*
  * Converts a color image to greyscale using a custom method.
  * Takes the average of RGB channels and applies it to all three channels.
  *
  * Parameters:
  *   src - source color image (input)
  *   dst - destination greyscale image (output)
  *
  * Returns: 0 on success
  */
int greyscale(cv::Mat& src, cv::Mat& dst);

/*
 * Applies a sepia tone filter to create an antique photo effect.
 * Each new RGB value is calculated from all three original channels using:
 *   Blue  = 0.272*R + 0.534*G + 0.131*B
 *   Green = 0.349*R + 0.686*G + 0.168*B
 *   Red   = 0.393*R + 0.769*G + 0.189*B
 * Values are clamped to 255 to prevent overflow.
 *
 * Parameters:
 *   src - source BGR color image
 *   dst - destination sepia-toned image
 *
 * Returns: 0 on success
 */
int sepiaTone(cv::Mat& src, cv::Mat& dst);

/*
 * Naive implementation of 5x5 Gaussian blur filter.
 * Uses the at() method to access pixels with a single nested loop.
 * Applies integer Gaussian kernel [1 2 4 2 1; 2 4 8 4 2; 4 8 16 8 4; 2 4 8 4 2; 1 2 4 2 1].
 * Outer 2 rows and columns are copied unchanged from source.
 *
 * Parameters:
 *   src - source BGR color image
 *   dst - destination blurred image
 *
 * Returns: 0 on success
 */
int blur5x5_1(cv::Mat& src, cv::Mat& dst);

/*
 * Optimized implementation of 5x5 Gaussian blur using separable filters.
 * Uses 1x5 horizontal [1 2 4 2 1] and 1x5 vertical [1 2 4 2 1] filters.
 * Avoids at() method, uses pointer arithmetic for faster access.
 * Outer 2 rows and columns receive non-zero but approximate values.
 *
 * Parameters:
 *   src - source BGR color image
 *   dst - destination blurred image
 *
 * Returns: 0 on success
 */
int blur5x5_2(cv::Mat& src, cv::Mat& dst);

/*
 * 3x3 Sobel X filter for horizontal edge detection.
 * Implemented as separable 1x3 filters: [-1 0 1] horizontal, [1 2 1] vertical.
 * Positive values indicate edges with intensity increasing to the RIGHT.
 * Output is 16-bit signed (CV_16SC3) to handle negative values in range [-255, 255].
 *
 * Parameters:
 *   src - source BGR color image (CV_8UC3)
 *   dst - destination gradient image (CV_16SC3)
 *
 * Returns: 0 on success
 */
int sobelX3x3(cv::Mat& src, cv::Mat& dst);

/*
 * 3x3 Sobel Y filter for vertical edge detection.
 * Implemented as separable 1x3 filters: [1 2 1] horizontal, [-1 0 1] vertical.
 * Positive values indicate edges with intensity increasing UPWARD.
 * Output is 16-bit signed (CV_16SC3) to handle negative values in range [-255, 255].
 *
 * Parameters:
 *   src - source BGR color image (CV_8UC3)
 *   dst - destination gradient image (CV_16SC3)
 *
 * Returns: 0 on success
 */
int sobelY3x3(cv::Mat& src, cv::Mat& dst);

/*
 * Computes gradient magnitude from Sobel X and Y images.
 * Uses Euclidean distance: magnitude = sqrt(sx*sx + sy*sy) for each channel.
 * Combines horizontal and vertical edge information into overall edge strength.
 *
 * Parameters:
 *   sx - Sobel X gradient image (CV_16SC3)
 *   sy - Sobel Y gradient image (CV_16SC3)
 *   dst - destination magnitude image (CV_8UC3, suitable for display)
 *
 * Returns: 0 on success
 */
int magnitude(cv::Mat& sx, cv::Mat& sy, cv::Mat& dst);

/*
 * Blurs and quantizes a color image to create a cartoon-like effect.
 * First applies blur to smooth the image, then reduces colors to specified levels.
 * Each color channel is quantized into 'levels' discrete values.
 *
 * Quantization algorithm:
 *   bucketSize = 255 / levels
 *   temp = value / bucketSize
 *   result = temp * bucketSize
 *
 * Parameters:
 *   src - source BGR color image
 *   dst - destination blurred and quantized image
 *   levels - number of discrete levels per channel (default: 10)
 *
 * Returns: 0 on success
 */
int blurQuantize(cv::Mat& src, cv::Mat& dst, int levels);

/*
 * TASK 12 - EFFECT 1
 * Creates an emboss/relief effect using Sobel gradients.
 * Takes dot product of gradient direction with light direction (0.7071, 0.7071).
 * This creates a 3D relief appearance as if lit from upper-left.
 *
 * Parameters:
 *   src - source BGR color image
 *   dst - destination embossed image
 *
 * Returns: 0 on success
 */
int embossEffect(cv::Mat& src, cv::Mat& dst);

/*
 * TASK 12 - EFFECT 2
 * Makes detected faces colorful while rest of image is greyscale.
 * Requires face detection to identify face regions.
 *
 * Parameters:
 *   src - source BGR color image
 *   dst - destination image with selective color
 *   faces - vector of detected face rectangles
 *
 * Returns: 0 on success
 */
int colorFaceGreyBackground(cv::Mat& src, cv::Mat& dst, std::vector<cv::Rect>& faces);

/*
 * TASK 12 - EFFECT 3
 * Cartoon effect inspired by bilateral filtering and edge detection.
 * Combines blur/quantization with edge overlay for cartoon appearance.
 * Multi-step process: bilateral-like smoothing + edge detection + color quantization.
 *
 * Parameters:
 *   src - source BGR color image
 *   dst - destination cartoonized image
 *
 * Returns: 0 on success
 */
int cartoonEffect(cv::Mat& src, cv::Mat& dst);

/*
 * EXTENSION - Depth-based Fog Effect
 * Adds atmospheric fog to the image based on depth information.
 * Distant objects (low depth values) appear more foggy.
 * Close objects (high depth values) remain clear.
 * Fog follows exponential falloff based on distance.
 *
 * Parameters:
 *   src - source BGR color image
 *   depthMap - greyscale depth map (0=far, 255=near)
 *   dst - destination image with fog applied
 *   fogDensity - controls how quickly fog accumulates (0.0-1.0)
 *   fogColor - RGB color of the fog (default: light grey)
 *
 * Returns: 0 on success
 */
int depthFog(cv::Mat& src, cv::Mat& depthMap, cv::Mat& dst,
    float fogDensity = 0.5f, cv::Vec3b fogColor = cv::Vec3b(200, 200, 200));

#endif // FILTER_H