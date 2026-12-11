# Predicting Cancerous Tumors from Histopathologic Cancer Dataset Using CNN

## Introduction

This project tackles a binary image classification task focused on identifying **metastatic cancer** in small patches extracted from larger digital pathology scans. The goal is to train a model to distinguish between **cancerous** (`1`) and **non-cancerous** (`0`) tissue samples based on image data.

Each image in the dataset is 96x96 pixels in size. A positive label (`1`) indicates the presence of **at least one pixel** of tumor tissue in the center 32x32 region of the image.

This is a learning project for **research use only**. It is not a diagnostic tool.

The dataset includes:
- Training images and corresponding labels
- Testing images (only displayed in the notebook, not scored)

Full dataset and competition details can be found on [Kaggle](https://www.kaggle.com/competitions/histopathologic-cancer-detection/data).

---

## Project Workflow

### 1. Setting Up the Environment
- Import required libraries including `TensorFlow`, `Keras`, and `sklearn`
- Configure GPU settings for efficient training

### 2. Exploratory Data Analysis (EDA)
- Summary statistics and visualizations of the training labels and image data
- Check for class imbalance and perform cleaning if necessary

### 3. Data Preprocessing
- Normalize pixel values (scale 0–1)
- Perform **data augmentation** on the training images:
  - Rotation
  - Zoom
  - Shear
  - Horizontal and vertical flips

### 4. Train/Validation Split
- Use an image data generator to split the dataset:
  - 80% for training
  - 20% for validation
- Validation images are only rescaled (not augmented or shuffled), and the split is seeded so it is repeatable

### 5. Base Model Architecture
- Build a simple CNN model using TensorFlow Keras
- Compile the model with appropriate optimizer and loss function
- Train the base model on the training set

### 6. Base Model Evaluation
- Evaluate base model performance on validation set using accuracy and loss metrics

### 7. Hyperparameter Tuning & Model Enhancement
- Increase learning rate from `0.0001` to `0.001`
- Add dropout layers and increase the dense layer from 256 to 512
- Add a batch normalization layer to improve training stability
- Train on full epochs (every batch, no shortened steps). Both CNNs use 6 epochs as a short demonstration

### 8. Tuned Model Evaluation
- Plot and compare training vs validation performance
- Final evaluation metrics to validate model performance
- AUC, sensitivity, specificity, confusion matrix and ROC curve on the full validation set

### 9. Pretrained CNN Comparison (ResNet50)
- Train a new output layer on top of ResNet50 with ImageNet weights (1 epoch)
- Unfreeze ResNet50 and fine-tune at a low learning rate (2 epochs)

---

## Discussion & Summary

- Reflections on model performance and training approach
- Discussion of results and comparison with baseline models
- Suggestions for improvement (e.g., using pre-trained CNNs, ensemble methods, etc.)

### Results

Scores on the full validation set (35,646 images, not augmented). Sensitivity is the share of cancer patches found. Specificity is the share of healthy patches cleared.

| Model | Epochs | AUC (95% CI) | Accuracy | Sensitivity | Specificity | Missed cancers | False alarms |
|---|---|---|---|---|---|---|---|
| Base CNN | 6 | 0.941 (0.939 to 0.943) | 0.866 | 0.809 | 0.922 | 3,394 | 1,390 |
| Tuned CNN | 6 | 0.927 (0.924 to 0.929) | 0.842 | 0.766 | 0.919 | 4,170 | 1,454 |
| ResNet50 (fine-tuned) | 1 + 2 | 0.980 (0.978 to 0.981) | 0.929 | 0.897 | 0.960 | 1,829 | 711 |

- The tuned CNN did not beat the base CNN in this run. The first version of this project reported 87% versus 80% validation accuracy, but that used augmented validation images and only part of the validation data each epoch, so those scores were noisy.
- ResNet50 is the best model, but it still misses about 1 in 10 cancer patches.

### Limitations

- These are short demonstration runs (6 epochs per CNN, 3 for ResNet50) to show how the models are built, validated and used. They are not tuned for the best score. More epochs with early stopping would likely improve results, along with a decaying learning rate, stain and color augmentation, class weights instead of discarding about 41,800 negative images, tuning batch size and optimizer, a stronger pretrained model such as EfficientNet, and ensembling.
- The best epoch was chosen on the same validation set, so the validation scores are somewhat optimistic.
- The dataset has no slide IDs, so patches from the same slide can be in both training and validation. The confidence intervals only reflect sampling variation and do not cover this, so true performance on new slides is probably lower.
- Not verified: results across other random seeds (GPU runs are not exactly repeatable), and the original model on this validation set (the original split was not seeded, so it cannot be rebuilt).
- The base CNN's learning-rate scheduler never lowers the rate, because its minimum rate equals its starting rate.

---

## Requirements

- Python 3.10 (TensorFlow 2.15.1 with GPU support, which on Windows needs WSL2)
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib / Seaborn
- Scikit-learn
- Pillow and OpenCV
- PyTorch / torchvision (only for the augmentation demo)

The images and labels are not included in this repo. Download them from [Kaggle](https://www.kaggle.com/competitions/histopathologic-cancer-detection/data) and set the `HIST_DATA_DIR` environment variable to that folder (otherwise the notebook looks for a `data` folder next to it). Then run `Hist.ipynb` from top to bottom.

---

