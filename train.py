"""
Train the from-scratch neural network on Iris, Wine, and Digits.

Usage:
  python train.py
  python train.py --dataset iris
"""

from __future__ import annotations

import argparse

from src.datasets import load_dataset
from src.neural_network import NeuralNetwork

# Hidden architecture tuned for each dataset size (course-style MLP)
CONFIG = {
    "iris": {"layers": [4, 16, 3], "lr": 0.15, "epochs": 3000},
    "wine": {"layers": [13, 32, 16, 3], "lr": 0.08, "epochs": 4000},
    "digits": {"layers": [64, 128, 64, 10], "lr": 0.1, "epochs": 2500},
}


def run_dataset(name: str) -> None:
    cfg = CONFIG[name]
    X_train, X_test, y_train, y_test, num_classes = load_dataset(name)  # type: ignore[arg-type]

    # Ensure output size matches classes
    layer_sizes = cfg["layers"].copy()
    layer_sizes[-1] = num_classes
    layer_sizes[0] = X_train.shape[1]

    print(f"\n{'=' * 60}")
    print(f"Dataset: {name.upper()}  |  train {X_train.shape[0]}  |  test {X_test.shape[0]}")
    print(f"Architecture: {layer_sizes}  |  lr={cfg['lr']}  |  epochs={cfg['epochs']}")
    print("=" * 60)

    model = NeuralNetwork(layer_sizes=layer_sizes, learning_rate=cfg["lr"], seed=42)
    model.fit(X_train, y_train, epochs=cfg["epochs"], verbose_every=cfg["epochs"] // 3)

    train_acc = model.accuracy(X_train, y_train)
    test_acc = model.accuracy(X_test, y_test)
    print(f"\nResults — {name}:")
    print(f"  Train accuracy: {train_acc:.2%}")
    print(f"  Test accuracy:  {test_acc:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NumPy neural network classifier")
    parser.add_argument(
        "--dataset",
        choices=["iris", "wine", "digits", "all"],
        default="all",
        help="Which dataset to train on (default: all)",
    )
    args = parser.parse_args()

    names = ["iris", "wine", "digits"] if args.dataset == "all" else [args.dataset]
    for name in names:
        run_dataset(name)

    print("\nDone. No TensorFlow or PyTorch used — NumPy + scikit-learn data only.\n")


if __name__ == "__main__":
    main()
