"""
CNN Image Classifier — CIFAR-10
================================
This script builds, trains, and evaluates a Convolutional Neural Network (CNN)
on the CIFAR-10 dataset (10 classes: airplane, car, bird, cat, deer,
dog, frog, horse, ship, truck).

What you will learn:
  - How to load and normalise image data
  - How to build a CNN using Keras Sequential API
  - How Conv2D, MaxPooling, BatchNorm, Dropout layers work
  - How to train with callbacks (EarlyStopping, ModelCheckpoint)
  - How to evaluate and visualise results
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ── Reproducibility ───────────────────────────────────────────────────────────
tf.random.set_seed(42)
np.random.seed(42)

# ── Config ────────────────────────────────────────────────────────────────────
IMG_SIZE    = 32        # CIFAR-10 images are 32×32 pixels
NUM_CLASSES = 10
BATCH_SIZE  = 64        # How many images to process per gradient update
EPOCHS      = 30        # Max training epochs (EarlyStopping will cut it short)
LEARNING_RATE = 0.001

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

os.makedirs("outputs", exist_ok=True)


# ── 1. Load & Preprocess Data ─────────────────────────────────────────────────
def load_data():
    """
    Load CIFAR-10 directly from Keras datasets (downloads ~170MB once).
    Returns normalised float32 arrays and one-hot encoded labels.
    """
    print("[INFO] Loading CIFAR-10 dataset...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

    # Normalise pixel values from [0, 255] → [0.0, 1.0]
    # This speeds up training and stabilises gradients.
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32")  / 255.0

    # One-hot encode labels: 3 → [0,0,0,1,0,0,0,0,0,0]
    y_train = keras.utils.to_categorical(y_train, NUM_CLASSES)
    y_test  = keras.utils.to_categorical(y_test,  NUM_CLASSES)

    print(f"  Train: {x_train.shape}  |  Test: {x_test.shape}")
    return x_train, y_train, x_test, y_test


# ── 2. Data Augmentation ──────────────────────────────────────────────────────
def build_augmentation():
    """
    Augmentation is applied ONLY during training to artificially expand the
    dataset and reduce overfitting. It randomly flips, rotates, and shifts
    each image — the model never sees the exact same image twice.
    """
    return keras.Sequential([
        layers.RandomFlip("horizontal"),         # Flip left↔right
        layers.RandomRotation(0.1),              # ±10% rotation
        layers.RandomZoom(0.1),                  # ±10% zoom
        layers.RandomTranslation(0.1, 0.1),      # Shift height/width ±10%
    ], name="augmentation")


# ── 3. Build the CNN Model ────────────────────────────────────────────────────
def build_model():
    """
    Architecture: 3 × [Conv2D → Conv2D → BatchNorm → MaxPool → Dropout]
                  → Flatten → Dense(512) → Dropout → Dense(10, softmax)

    Layer explanations:
      Conv2D        — learns spatial features (edges, textures, shapes)
      BatchNorm     — normalises activations, speeds training, reduces overfitting
      MaxPooling2D  — downsamples feature maps, keeps strongest signals
      Dropout       — randomly zeros neurons during training to prevent overfitting
      Dense(softmax)— final classification layer; outputs probability per class
    """
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # Augmentation (only active during training)
    x = build_augmentation()(inputs)

    # ── Block 1 — detect low-level features (edges, colours) ──
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)          # 32×32 → 16×16
    x = layers.Dropout(0.25)(x)

    # ── Block 2 — detect mid-level features (corners, curves) ──
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)          # 16×16 → 8×8
    x = layers.Dropout(0.25)(x)

    # ── Block 3 — detect high-level features (object parts) ──
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)          # 8×8 → 4×4
    x = layers.Dropout(0.4)(x)

    # ── Classifier head ──
    x = layers.Flatten()(x)                     # 4×4×128 → 2048 vector
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="cifar10_cnn")
    return model


# ── 4. Train ──────────────────────────────────────────────────────────────────
def train(model, x_train, y_train, x_test, y_test):
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss="categorical_crossentropy",   # Standard for multi-class classification
        metrics=["accuracy"]
    )

    model.summary()

    callbacks = [
        # Stop training if val_accuracy doesn't improve for 7 epochs
        keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True, monitor="val_accuracy"),
        # Save the best model checkpoint
        keras.callbacks.ModelCheckpoint("outputs/best_model.keras", save_best_only=True, monitor="val_accuracy"),
        # Reduce LR if stuck
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]

    print("\n[INFO] Training...")
    history = model.fit(
        x_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(x_test, y_test),
        callbacks=callbacks,
        verbose=1,
    )
    return history


# ── 5. Visualise Training ─────────────────────────────────────────────────────
def plot_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history["accuracy"],     label="Train Accuracy")
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy")
    ax1.set_title("Model Accuracy"); ax1.set_xlabel("Epoch"); ax1.legend()

    ax2.plot(history.history["loss"],     label="Train Loss")
    ax2.plot(history.history["val_loss"], label="Val Loss")
    ax2.set_title("Model Loss"); ax2.set_xlabel("Epoch"); ax2.legend()

    plt.tight_layout()
    plt.savefig("outputs/training_curves.png", dpi=150)
    print("[INFO] Saved outputs/training_curves.png")
    plt.close()


# ── 6. Evaluate ───────────────────────────────────────────────────────────────
def evaluate(model, x_test, y_test):
    print("\n[INFO] Evaluating on test set...")
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"  Test Accuracy: {acc*100:.2f}%  |  Test Loss: {loss:.4f}")

    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    y_true = np.argmax(y_test, axis=1)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title("Confusion Matrix"); plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    print("[INFO] Saved outputs/confusion_matrix.png")
    plt.close()


# ── 7. Visualise Predictions ──────────────────────────────────────────────────
def visualise_predictions(model, x_test, y_test):
    """Show a 4×4 grid of test images with predicted vs true labels."""
    indices = np.random.choice(len(x_test), 16, replace=False)
    images  = x_test[indices]
    y_pred  = np.argmax(model.predict(images, verbose=0), axis=1)
    y_true  = np.argmax(y_test[indices], axis=1)

    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i])
        color = "green" if y_pred[i] == y_true[i] else "red"
        ax.set_title(f"P: {CLASS_NAMES[y_pred[i]]}\nT: {CLASS_NAMES[y_true[i]]}", color=color, fontsize=8)
        ax.axis("off")
    plt.suptitle("Predictions (Green=Correct, Red=Wrong)", fontsize=12)
    plt.tight_layout()
    plt.savefig("outputs/predictions.png", dpi=150)
    print("[INFO] Saved outputs/predictions.png")
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    x_train, y_train, x_test, y_test = load_data()
    model = build_model()
    history = train(model, x_train, y_train, x_test, y_test)
    plot_history(history)
    evaluate(model, x_test, y_test)
    visualise_predictions(model, x_test, y_test)
    model.save("outputs/final_model.keras")
    print("\n[DONE] All outputs saved to ./outputs/")
