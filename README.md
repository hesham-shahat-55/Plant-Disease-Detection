# Plant Disease Detection Using AlexNet

## Overview
Plant Disease Detection is a deep-learning project that classifies plant leaf images into disease categories using a custom AlexNet model implemented with PyTorch. The notebook covers dataset preparation, exploratory data analysis, preprocessing, model training, evaluation, saving/loading, and single-image prediction.

## Project Workflow
1. **Environment setup** – imports PyTorch, Torchvision, NumPy, Pandas, Matplotlib, Seaborn, PIL, and scikit-learn.
2. **Dataset collection** – loads the PlantVillage dataset from Google Drive.
3. **Exploratory data analysis** – examines class distribution and image properties and visualizes sample images.
4. **Preprocessing** – resizes/crops images to 224 × 224, normalizes them using ImageNet mean and standard deviation, and applies data augmentation to training images.
5. **Dataset splitting** – creates stratified training, validation, and test sets using an 80% / 10% / 10% split.
6. **Model architecture** – builds a custom AlexNet convolutional neural network.
7. **Training** – trains with Adam and Cross-Entropy Loss, tracking training and validation loss/accuracy and retaining the best validation checkpoint.
8. **Evaluation** – reports test loss, test accuracy, a classification report, and a confusion matrix.
9. **Prediction** – loads the saved checkpoint and predicts the class and confidence for an input leaf image.

## Technologies
- Python
- PyTorch and Torchvision
- NumPy and Pandas
- Matplotlib and Seaborn
- scikit-learn
- Pillow (PIL)
- Google Colab / Google Drive

## Dataset
The notebook expects the PlantVillage dataset at:

`/content/drive/MyDrive/Plant_Disease_Detection/dataset/PlantVillage`
https://drive.google.com/drive/folders/1H7DJFVrzglNMbkAnUx1YpY4BujGpnKqi?usp=drive_link

The code selects up to 200 images per class (limited by the smallest class), then performs a stratified 80/10/10 train-validation-test split. The exact number of classes and images depends on the dataset version available when the notebook is run.

## Model and Training Configuration
| Setting | Value |
|---|---|
| Architecture | Custom AlexNet |
| Input image size | 224 × 224 |
| Batch size | 32 |
| Epochs | 30 |
| Learning rate | 0.0003 |
| Optimizer | Adam |
| Loss function | CrossEntropyLoss |
| Compute device | CUDA when available, otherwise CPU |

### Image preprocessing
- Training: random resized crop, horizontal flip, rotation, color jitter, tensor conversion, and normalization.
- Validation/testing: resize to 256, center crop to 224, tensor conversion, and normalization.
- Normalization mean: `[0.485, 0.456, 0.406]`
- Normalization standard deviation: `[0.229, 0.224, 0.225]`

## Getting Started

### 1. Open the notebook
Open `Plant_Disease_Detection.ipynb` in Google Colab.

### 2. Prepare Google Drive
The notebook mounts Google Drive. Place the PlantVillage dataset in the directory shown in the Dataset section, preserving its class-folder structure.

### 3. Run the notebook
Run the cells in order, from environment setup through prediction. A CUDA-enabled GPU is used automatically when available; otherwise, execution falls back to CPU.

### 4. Prediction
After training and saving the checkpoint, use the notebook's `predict_image()` function with the path to a leaf image. It returns the predicted class name and confidence percentage and displays the image with the prediction.

## Saved Model
The notebook saves the checkpoint to:

`/content/drive/MyDrive/best_alexnet.pth`

The checkpoint contains the model state dictionary, class names, number of classes, and input size.

## Evaluation
The notebook evaluates the selected model on the test set and displays:
- Test loss
- Test accuracy
- Precision, recall, and F1-score by class
- Confusion matrix
- Training and validation loss/accuracy curves

No fixed accuracy value is stated here because the result is produced when the notebook is run.

## Repository Structure
A suggested repository layout:

```text
Plant-Disease-Detection/
├── Plant_Disease_Detection(1).ipynb
├── README.md
├── dataset/
│   └── PlantVillage/
├── models/
├── results/
└── requirements.txt
```

The dataset and generated model files are not included in this repository layout by default; add them separately if appropriate and permitted.

## Notes
- The notebook currently uses Google Drive paths. Update `DATASET_PATH` and `MODEL_PATH` if your folder locations differ.
- Keep the dataset's class-folder structure intact so `torchvision.datasets.ImageFolder` can identify labels.
- Prediction confidence is the model's softmax score; it should not be interpreted as a guarantee that a diagnosis is correct.
- This project is an image-classification demonstration and should not replace expert agricultural assessment.

## Authors
Hesham Shahat , 
Mina Danial
