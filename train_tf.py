"""
train_tf.py — CNN Image Classifier using TensorFlow/Keras
Train a CNN on CIFAR-10 (10 classes: airplane, car, bird, cat, deer,
dog, frog, horse, ship, truck).

Usage:
    python train_tf.py
    python train_tf.py --epochs 50 --batch-size 128
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

tf.random.set_seed(42)
np.random.seed(42)

CLASS_NAMES = ["airplane","automobile","bird","cat","deer",
               "dog","frog","horse","ship","truck"]
os.makedirs("outputs", exist_ok=True)


def load_data():
    """Load CIFAR-10 and return normalised float32 arrays with one-hot labels."""
    (x_tr, y_tr), (x_te, y_te) = keras.datasets.cifar10.load_data()
    x_tr = x_tr.astype("float32") / 255.0
    x_te = x_te.astype("float32") / 255.0
    y_tr = keras.utils.to_categorical(y_tr, 10)
    y_te = keras.utils.to_categorical(y_te, 10)
    print(f"Train: {x_tr.shape} | Test: {x_te.shape}")
    return x_tr, y_tr, x_te, y_te


def build_augmentation():
    """Return a Keras Sequential augmentation pipeline for training."""
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.1, 0.1),
    ], name="augmentation")


def build_model():
    """
    Build a 3-block CNN with BatchNorm and Dropout.

    Architecture:
        3 x [Conv2D → Conv2D → BatchNorm → MaxPool → Dropout]
        → Flatten → Dense(512) → Dropout → Dense(10, softmax)
    """
    inputs = keras.Input(shape=(32, 32, 3))
    x = build_augmentation()(inputs)

    for filters, drop in [(32, 0.25), (64, 0.25), (128, 0.4)]:
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(drop)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(10, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="cifar10_cnn_tf")


def train(model, x_tr, y_tr, x_te, y_te, epochs, batch_size):
    """Compile and train the model with EarlyStopping and LR reduction."""
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    callbacks = [
        keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True, monitor="val_accuracy"),
        keras.callbacks.ModelCheckpoint("outputs/best_model_tf.keras", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]
    return model.fit(x_tr, y_tr, epochs=epochs, batch_size=batch_size,
                     validation_data=(x_te, y_te), callbacks=callbacks)


def plot_history(history):
    """Save training/validation accuracy and loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history.history["accuracy"],     label="Train")
    ax1.plot(history.history["val_accuracy"], label="Val")
    ax1.set_title("Accuracy"); ax1.legend()
    ax2.plot(history.history["loss"],     label="Train")
    ax2.plot(history.history["val_loss"], label="Val")
    ax2.set_title("Loss"); ax2.legend()
    plt.tight_layout()
    plt.savefig("outputs/training_curves_tf.png", dpi=150)
    plt.close()
    print("Saved: outputs/training_curves_tf.png")


def evaluate(model, x_te, y_te):
    """Print classification report and save confusion matrix."""
    loss, acc = model.evaluate(x_te, y_te, verbose=0)
    print(f"\nTest Accuracy: {acc*100:.2f}% | Loss: {loss:.4f}")
    y_pred = np.argmax(model.predict(x_te, verbose=0), axis=1)
    y_true = np.argmax(y_te, axis=1)
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title("Confusion Matrix — TensorFlow"); plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix_tf.png", dpi=150)
    plt.close()
    print("Saved: outputs/confusion_matrix_tf.png")


def visualise_predictions(model, x_te, y_te):
    """Save a 4×4 grid of predictions with colour-coded correct/wrong labels."""
    idx     = np.random.choice(len(x_te), 16, replace=False)
    images  = x_te[idx]
    y_pred  = np.argmax(model.predict(images, verbose=0), axis=1)
    y_true  = np.argmax(y_te[idx], axis=1)
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i])
        color = "green" if y_pred[i] == y_true[i] else "red"
        ax.set_title(f"P:{CLASS_NAMES[y_pred[i]]}\nT:{CLASS_NAMES[y_true[i]]}", color=color, fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("outputs/predictions_tf.png", dpi=150)
    plt.close()
    print("Saved: outputs/predictions_tf.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    x_tr, y_tr, x_te, y_te = load_data()
    model   = build_model()
    history = train(model, x_tr, y_tr, x_te, y_te, args.epochs, args.batch_size)
    plot_history(history)
    evaluate(model, x_te, y_te)
    visualise_predictions(model, x_te, y_te)
    model.save("outputs/final_model_tf.keras")
    print("\nDone. All outputs saved to ./outputs/")
