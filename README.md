# Neural Network Classifier — Multi-Class (Iris, Digits, Wine)

Deep learning **course project (2025)** — a fully custom feedforward neural network built **from scratch in NumPy** (no TensorFlow or PyTorch).

Implements **ReLU** hidden layers, **Softmax** output, **Cross-Entropy** loss, and **backpropagation** for multi-class classification on three benchmark datasets.

**Author:** [Kamalakar Marthineni](https://github.com/kamalakar-py) · [Portfolio](https://kamalakar-dev.vercel.app)

---

## What this project does

| Dataset | Samples | Features | Classes |
|---------|---------|----------|---------|
| **Iris** | 150 | 4 | 3 |
| **Wine** | 178 | 13 | 3 |
| **Digits** | 1,797 | 64 | 10 |

For each dataset the script:

1. Loads and standardizes data (scikit-learn loaders only — not for training the network)
2. Trains an MLP with gradient descent
3. Reports **train** and **test** accuracy

---

## Architecture

```
Input → [ReLU hidden layers] → Softmax → class probabilities
Loss: Cross-entropy  |  Update: backpropagation + gradient descent
```

Example (Iris): `4 → 16 → 3`

---

## Quick start

```powershell
cd C:\Users\Kamalakar\Desktop\neural-network-classifier
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
```

Train one dataset only:

```powershell
python train.py --dataset digits
```

---

## Project structure

| File | Purpose |
|------|---------|
| `train.py` | CLI — trains Iris, Wine, Digits |
| `src/neural_network.py` | Network, forward pass, backprop, loss |
| `src/datasets.py` | Load & split datasets, scaling |

---

## Key implementation details (for interviews)

- **Softmax + Cross-Entropy:** output gradient simplifies to `(predicted_probs - true_labels) / m`
- **Hidden layers:** ReLU activation; derivatives applied in backprop
- **Initialization:** He-style scaling for stable training
- **No autograd:** gradients implemented manually

---

## Tech stack

- **NumPy** — network math
- **Pandas** — (available for extensions; core training uses NumPy arrays)
- **scikit-learn** — dataset loading, train/test split, `StandardScaler` only

---

## License

MIT — personal educational project.
