Shrub Detection TinyML
This repository contains a machine learning pipeline designed to detect and classify shrubs from images. The project is specifically optimized for TinyML applications, allowing the resulting model to run on resource-constrained edge devices such as Arduinos or other microcontrollers.

Features
Image Preprocessing: Utilizes ImageDataGenerator for real-time data augmentation, including rotation, shifts, shear, and flips to improve model robustness.

CNN Architecture: Implements a Convolutional Neural Network (CNN) with three convolutional layers followed by max-pooling, designed for 64x64 RGB input images.

Quantization-Aware Training (QAT): Uses the TensorFlow Model Optimization Toolkit to simulate quantization during training, ensuring higher accuracy when the model is converted to a fixed-point format.

TFLite Conversion: Converts the trained model into a fully quantized INT8 TFLite format to minimize memory footprint and optimize inference speed on edge hardware.

Model Architecture
The model is built using the Keras Sequential API with the following structure:

Conv2D (16 filters, 3x3) + ReLU Activation

MaxPooling2D (2x2)

Conv2D (32 filters, 3x3) + ReLU Activation

MaxPooling2D (2x2)

Conv2D (64 filters, 3x3) + ReLU Activation

MaxPooling2D (2x2)

Flatten

Dense (128 units) + ReLU Activation

Dropout (0.5) for overfitting prevention

Dense (Output) + Softmax Activation

Prerequisites
To run the training and conversion script, you will need the following libraries:

TensorFlow 2.x

TensorFlow Model Optimization (tensorflow_model_optimization)

NumPy

Scikit-learn

Usage
1. Dataset Preparation
Ensure your dataset is organized in a directory structure compatible with flow_from_directory. The script currently expects the dataset at:
..\ShrubDetection\shrubs.v1i.tensorflow.

2. Training and Optimization
Run the TinyML.py script to train the initial model, perform quantization-aware training, and generate the optimized TFLite file:

Bash
python TinyML.py
3. Output
Upon successful execution, the script generates a file named tinyml_arduino_model.tflite. The script will also print the final model size in KB, allowing you to verify if it fits within the memory limits of your target device.

Optimization Details
The model uses Full INT8 Quantization. This process converts both the weights and the activations to 8-bit integers, which is essential for running models on hardware that lacks floating-point units.
