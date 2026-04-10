/*
 * Divya Vinaybhai Patel
 * Date: January 25, 2026
 * Purpose: Read an image from a file and display it in a window.
 *          Program quits when user presses 'q'.
 */

#include <opencv2/opencv.hpp>
#include <iostream>

int main(int argc, char* argv[]) {
    // Check if image path is provided as command line argument
    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <image_path>" << std::endl;
        std::cout << "Example: " << argv[0] << " test_image.jpg" << std::endl;
        return -1;
    }

    // Read the image from file
    cv::Mat image = cv::imread(argv[1]);

    // Check if image was loaded successfully
    if (image.empty()) {
        std::cout << "Error: Could not read the image from " << argv[1] << std::endl;
        return -1;
    }

    // Display image dimensions
    std::cout << "Image loaded successfully!" << std::endl;
    std::cout << "Image size: " << image.cols << " x " << image.rows << std::endl;
    std::cout << "Press 'q' to quit" << std::endl;

    // Create a window to display the image
    cv::namedWindow("Image Display", cv::WINDOW_AUTOSIZE);

    // Display the image
    cv::imshow("Image Display", image);

    // Enter a loop, waiting for keypress
    while (true) {
        char key = cv::waitKey(0);  // Wait indefinitely for a keypress

        if (key == 'q' || key == 'Q') {
            std::cout << "Quitting program..." << std::endl;
            break;
        }
        else if (key == 's' || key == 'S') {
            // Optional: Save the image
            std::string filename = "saved_image.jpg";
            cv::imwrite(filename, image);
            std::cout << "Image saved as " << filename << std::endl;
        }
        else {
            std::cout << "Key pressed: " << key << " (Press 'q' to quit)" << std::endl;
        }
    }

    // Clean up
    cv::destroyAllWindows();

    return 0;
}