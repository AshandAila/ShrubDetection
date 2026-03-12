# Shrub Detection TinyML

This repository contains a machine learning pipeline for detecting and classifying shrubs in images, optimized for deployment on edge devices like Arduino using TinyML techniques.

## Features

* **Image Classification**: Identifies various shrub types from 64x64 RGB images.
* **Data Augmentation**: Enhances training data using `ImageDataGenerator` with rotation, shifts, shear, and horizontal flips.
* **Edge Optimization**: Implements Quantization-Aware Training (QAT) to maintain accuracy after conversion to a fixed-point format.
* **INT8 Quantization**: Converts the final model to a fully quantized INT8 TFLite format for efficient execution on microcontrollers.

## Model Architecture

The model is a Convolutional Neural Network (CNN) built with the Keras Sequential API:

1.  **Convolutional Layer**: 16 filters (3x3), ReLU activation.
2.  **Max Pooling**: 2x2.
3.  **Convolutional Layer**: 32 filters (3x3), ReLU activation.
4.  **Max Pooling**: 2x2.
5.  **Convolutional Layer**: 64 filters (3x3), ReLU activation.
6.  **Max Pooling**: 2x2.
7.  **Flattening Layer**.
8.  **Dense Layer**: 128 units, ReLU activation.
9.  **Dropout**: 0.5 rate for regularization.
10. **Output Layer**: Dense layer with Softmax activation based on the number of classes.

## Requirements

The following dependencies are required to run the `TinyML.py` script:

* TensorFlow 2.x
* TensorFlow Model Optimization (tfmot)
* NumPy
* Scikit-learn

## Usage

### 1. Dataset Setup
The script expects a dataset structured for `flow_from_directory` located at `..\ShrubDetection\shrubs.v1i.tensorflow`.

### 2. Training and Conversion
Run the main script to train the model and generate the optimized TFLite file:

```bash
python TinyML.py
