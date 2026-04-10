# CS 5330 Project 1: Real-time Filtering
## Video Special Effects

---

## Author Information
**Name:** Divya Vinaybhai Patel  
**Date:** January 25, 2026  
**Course:** CS 5330 - Pattern Recognition & Computer Vision  
**Semester:** Spring 2026

---

## Project Overview
This project implements real-time video filtering with various image processing effects including greyscale conversion, sepia tone, blur, edge detection, face detection, depth estimation, and custom creative effects.

---

## Submitted Files

### Core Implementation Files
1. **imgDisplay.cpp** - Static image display program
2. **vidDisplay.cpp** - Real-time video capture and filtering (main program)
3. **filter.cpp** - Implementation of all image filtering functions
4. **filter.h** - Header file with function declarations for filters
5. **faceDetect.cpp** - Face detection implementation
6. **faceDetect.h** - Face detection function declarations
7. **timeBlur.cpp** - Performance timing comparison for blur implementations
8. **DA2Network.hpp** - Depth Anything V2 network wrapper (extension)

### Required Data Files
9. **haarcascade_frontalface_alt2.xml** - Haar Cascade classifier for face detection

### Documentation
10. **README.md** - This file
11. **Project1_Report.pdf** - Complete project report with images and analysis

---

## Video Demonstrations
<!-- Add your video links here if applicable -->
- **Project Demo:** [https://drive.google.com/file/d/1CMf-mKuoEFR0xkXgwd2wOKD6jyN-NIZm/view?usp=sharing]
- **Extention Demo:** [https://drive.google.com/file/d/18FRiAvx3h9zOUmxhHThTuK6chtOoY0OV/view?usp=sharing]
---

## Features Implemented

### Required Tasks (Tasks 1-10)
✅ **Task 1:** Display an image from a file (`imgDisplay.cpp`)  
✅ **Task 2:** Display a video from a live camera feed (`vidDisplay.cpp`)  
✅ **Task 3:** Greyscale conversion using OpenCV's `cvtColor`  
✅ **Task 4:** Custom greyscale conversion (average method)  
✅ **Task 5:** Sepia tone filter  
✅ **Task 6:** Blur filter - naive implementation (`blur5x5_1`)  
✅ **Task 7:** Optimized blur filter with separable filters (`blur5x5_2`)  
✅ **Task 8:** Sobel X and Y filters (3×3, separable)  
✅ **Task 9:** Gradient magnitude computation  
✅ **Task 10:** Blur and quantize filter (cartoon effect base)  
✅ **Task 11:** Face detection using Haar Cascades  

### Extension Tasks (Tasks 12+)
✅ **Task 12 - Creative Effect 1:** Emboss effect (3D relief using directional lighting)  
✅ **Task 12 - Creative Effect 2:** Selective color (color faces, grey background)  
✅ **Task 12 - Creative Effect 3:** Advanced cartoon effect with edge detection  
✅ **Extension:** Depth estimation using Depth Anything V2 neural network  
✅ **Extension:** Depth-based background blur (portrait mode effect)  
✅ **Extension:** Depth-based fog effect  
✅ **Extension:** Interactive trackbars for real-time parameter adjustment  

---

## Controls (vidDisplay.cpp)

### Basic Filters
- **'n'** - Normal (color) mode
- **'g'** - OpenCV greyscale
- **'h'** - Custom greyscale (average method)
- **'e'** - Sepia tone
- **'b'** - Blur (5×5 Gaussian) - **displays timing information**

### Edge Detection
- **'x'** - Sobel X (vertical edges)
- **'y'** - Sobel Y (horizontal edges)
- **'m'** - Gradient magnitude

### Advanced Effects
- **'l'** - Blur and quantize (adjustable with trackbar)
- **'f'** - Face detection with bounding boxes
- **'1'** - Emboss effect
- **'2'** - Color face with grey background
- **'3'** - Cartoon effect (adjustable with trackbars)

### Depth Effects (Extension - requires model_fp16.onnx)
- **'d'** - Depth map visualization
- **'p'** - Depth-based background blur
- **'4'** - Depth-based fog effect (adjustable with trackbar)

### Utility
- **'s'** - Save current frame as JPEG
- **'q'** - Quit application

---


## Build Requirements

### Required Libraries
- **OpenCV 4.x** (tested with 4.5.0+)
- **C++14 compiler** (Visual Studio 2022 recommended)

### Optional (for depth extensions)
- **ONNX Runtime** (for Depth Anything V2)
- **model_fp16.onnx** (Depth Anything V2 model file)

### Build Instructions
1. Open `Project1.sln` in Visual Studio 2022
2. Ensure OpenCV is properly configured in project properties
3. Build in Debug or Release mode
4. Place `haarcascade_frontalface_alt2.xml` in the output directory
5. (Optional) Place `model_fp16.onnx` in output directory for depth features





## Time Travel Days
**Using time travel days:** No  
**Days used:** 0

---

## References
- OpenCV Documentation: https://docs.opencv.org/
- Separable Filters: Digital Image Processing (Gonzalez & Woods)
- Haar Cascades: Viola-Jones Face Detection Algorithm
- Depth Anything V2: https://github.com/DepthAnything/Depth-Anything-V2


---

**Submission Date:** January 25, 2026  
**Status:** Complete - All required tasks and extensions implemented