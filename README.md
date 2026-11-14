# Deep Face Detection Model with Python and TensorFlow

A learning project that trains a deep learning model to detect faces in images and run real-time face detection from a webcam.

## What it does

- Collects face images from a webcam with OpenCV
- Annotates them with bounding boxes and augments them with Albumentations
- Trains a detection model with two heads: face / no-face classification and bounding-box regression
- Runs live face detection from the webcam using the trained model

## Dataset

Self-collected: 30 webcam images captured into `data/images`, split into train/test partitions in `data/`, with augmented copies in `augData/`. Labels are bounding-box coordinates stored alongside the images.

## Model

Built with the Keras functional API, input size 120x120x3:

- **Backbone:** VGG16 (`include_top=False`, ImageNet weights)
- **Classification head:** GlobalMaxPooling2D, Dense(2048, relu), Dense(1, sigmoid)
- **Bounding-box head:** a regression branch predicting box coordinates
- **Losses:** separate classification and regression losses, combined into a total loss

The trained model is saved as `facetracker.h5`.

## Results

Final-epoch losses logged in the notebook: total loss 0.0019 (train) / 0.0030 (validation), split into classification loss ~0.00002 / 0.00007 and regression loss ~0.0019 / 0.0029. No accuracy metric is reported; detection quality is judged visually on predictions and the live webcam feed.

## Project structure

```
face detection code.ipynb   # data collection, augmentation, training, live detection
facetracker.h5              # trained model
data/                       # train/test images and labels
augData/                    # augmented train/test images and labels
live_detection/             # sample frames captured during live detection
```

## How to run

1. Install the dependencies: TensorFlow, OpenCV, Albumentations, Matplotlib, NumPy.
2. Open `face detection code.ipynb` in Jupyter and run the cells in order.
3. The data-collection and live-detection cells need a webcam. To skip retraining, load `facetracker.h5` and run the prediction / real-time sections directly.
