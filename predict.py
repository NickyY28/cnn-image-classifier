"""
predict.py — Single-image inference (TensorFlow or PyTorch)

Usage:
    python predict.py --image dog.jpg --framework tf
    python predict.py --image cat.jpg --framework torch
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

CLASS_NAMES = ["airplane","automobile","bird","cat","deer",
               "dog","frog","horse","ship","truck"]


def predict_tf(image_path: str, model_path: str = "outputs/best_model_tf.keras"):
    """Run inference with a saved TensorFlow/Keras model."""
    import tensorflow as tf
    from tensorflow import keras

    model     = keras.models.load_model(model_path)
    img       = tf.keras.utils.load_img(image_path, target_size=(32, 32))
    arr       = tf.keras.utils.img_to_array(img) / 255.0
    batch     = np.expand_dims(arr, 0)
    probs     = model.predict(batch, verbose=0)[0]
    return probs


def predict_torch(image_path: str, model_path: str = "outputs/best_model_torch.pth"):
    """Run inference with a saved PyTorch model."""
    import torch
    import torchvision.transforms as T
    from PIL import Image
    from train_torch import CIFAR10CNN

    transform = T.Compose([
        T.Resize((32, 32)),
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    model = CIFAR10CNN()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    img   = Image.open(image_path).convert("RGB")
    batch = transform(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1).squeeze().numpy()
    return probs


def show_result(image_path: str, probs: np.ndarray, framework: str):
    """Display image with top-5 predictions bar chart."""
    top5_idx   = probs.argsort()[::-1][:5]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    from PIL import Image
    ax1.imshow(Image.open(image_path))
    ax1.set_title(f"Predicted: {CLASS_NAMES[top5_idx[0]]} ({probs[top5_idx[0]]*100:.1f}%)")
    ax1.axis("off")

    colors = ["#2563EB"] + ["#94a3b8"] * 4
    ax2.barh([CLASS_NAMES[i] for i in top5_idx[::-1]],
             [probs[i]*100  for i in top5_idx[::-1]], color=colors[::-1])
    ax2.set_xlabel("Confidence (%)")
    ax2.set_title(f"Top-5 Predictions ({framework.upper()})")

    plt.tight_layout()
    out = f"outputs/prediction_{framework}.png"
    plt.savefig(out, dpi=150)
    plt.show()
    print(f"Saved: {out}")

    print(f"\nTop prediction : {CLASS_NAMES[top5_idx[0]]} ({probs[top5_idx[0]]*100:.1f}%)")
    for i in top5_idx:
        print(f"  {CLASS_NAMES[i]:<12} {probs[i]*100:5.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",     required=True)
    parser.add_argument("--framework", choices=["tf", "torch"], default="tf")
    args = parser.parse_args()

    probs = predict_tf(args.image) if args.framework == "tf" else predict_torch(args.image)
    show_result(args.image, probs, args.framework)
