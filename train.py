import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.nn_backprop import NeuralNetwork


def process_images(dir_path, label):
    images, labels = [], []
    for img_path in Path(dir_path).glob("*.jpg"):
        img = Image.open(img_path).convert("L").resize((64, 64))
        images.append(np.array(img).flatten() / 255.0)
        labels.append(label)
    return images, labels


def main():
    base = Path(__file__).parent
    os.makedirs(base / "results", exist_ok=True)
    os.makedirs(base / "models", exist_ok=True)

    cat_imgs, cat_labels = process_images(base / "cats_set", 0)
    dog_imgs, dog_labels = process_images(base / "dogs_set", 1)

    if not cat_imgs and not dog_imgs:
        print("No images found")
        return

    X = np.array(cat_imgs + dog_imgs, dtype=np.float32)
    y = np.array(cat_labels + dog_labels, dtype=np.float32).reshape(-1, 1)

    split = int(0.8 * len(X))
    X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]

    nn = NeuralNetwork(X_train.shape[1], 64, 1, 0.01)
    nn.train(X_train, y_train, epochs=100)

    plt.figure(figsize=(10, 6))
    plt.plot(nn.losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.grid(True)
    plt.savefig(base / "results" / "loss_history.png")
    plt.show()

    acc = np.mean(nn.predict(X_test).flatten() == y_test.flatten()) * 100
    print(f"Accuracy: {acc:.2f}%")

    dirname = os.path.dirname(base / "models" / "model.pkl")
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    with open(base / "models" / "model.pkl", "wb") as f:
        pickle.dump(
            {
                k: getattr(nn, k)
                for k in [
                    "W1",
                    "b1",
                    "W2",
                    "b2",
                    "input_size",
                    "hidden_size",
                    "output_size",
                ]
            },
            f,
        )


if __name__ == "__main__":
    main()
