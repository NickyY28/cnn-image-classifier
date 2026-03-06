# CNN Image Classifier — CIFAR-10

A Convolutional Neural Network trained on CIFAR-10 (10 classes), implemented in both TensorFlow/Keras and PyTorch for direct framework comparison.

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red) ![Accuracy](https://img.shields.io/badge/Test%20Accuracy-~82%25-brightgreen)

---

## Overview

Trains a CNN to classify images into: `airplane · automobile · bird · cat · deer · dog · frog · horse · ship · truck`

**Both implementations share the same architecture:**
```
Input (32×32×3)
→ Conv2D(32) → Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25)
→ Conv2D(64) → Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25)
→ Conv2D(128) → Conv2D(128) → BatchNorm → MaxPool → Dropout(0.4)
→ Flatten → Dense(512) → Dropout(0.5) → Dense(10, softmax)
```

---

## Setup & Run

```bash
pip install -r requirements.txt

# TensorFlow
python train_tf.py --epochs 30 --batch-size 64

# PyTorch
python train_torch.py --epochs 30 --batch-size 64 --device cpu

# Predict on a single image
python predict.py --image path/to/image.jpg --framework tf
python predict.py --image path/to/image.jpg --framework torch
```

---

## Structure

```
1_cnn_classifier/
├── train_tf.py       # TensorFlow/Keras training
├── train_torch.py    # PyTorch training
├── predict.py        # Inference (both frameworks)
├── requirements.txt
└── outputs/          # Models + plots saved here
```

---

## Results

| Metric | TensorFlow | PyTorch |
|--------|-----------|---------|
| Test Accuracy | ~82% | ~83% |
| Parameters | ~1.2M | ~1.2M |
| Train time (CPU) | ~20 min | ~18 min |

Outputs saved after training: `training_curves`, `confusion_matrix`, `predictions` grid.

---

## Key Differences: TF vs PyTorch

| | TensorFlow/Keras | PyTorch |
|---|---|---|
| Model definition | `keras.Sequential` / Functional API | `nn.Module` subclass |
| Training loop | `model.fit()` | Manual epoch loop |
| Data loading | `keras.datasets` | `torchvision.DataLoader` |
| LR scheduling | `ReduceLROnPlateau` | `CosineAnnealingLR` |
| Augmentation | Keras layers (in model graph) | `torchvision.transforms` |

---
