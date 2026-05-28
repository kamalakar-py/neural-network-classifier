"""Load Iris, Wine, and Digits datasets for training."""

from typing import Literal

import numpy as np
from sklearn.datasets import load_digits, load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DatasetName = Literal["iris", "wine", "digits"]


def load_dataset(
    name: DatasetName,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Returns X_train, X_test, y_train, y_test, num_classes.
  Labels are integer class indices (not one-hot).
    """
    if name == "iris":
        bundle = load_iris()
    elif name == "wine":
        bundle = load_wine()
    elif name == "digits":
        bundle = load_digits()
    else:
        raise ValueError(f"Unknown dataset: {name}")

    X = StandardScaler().fit_transform(bundle.data.astype(np.float64))
    y = bundle.target.astype(np.int64)
    num_classes = len(np.unique(y))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, num_classes


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    out = np.zeros((y.shape[0], num_classes), dtype=np.float64)
    out[np.arange(y.shape[0]), y] = 1.0
    return out
