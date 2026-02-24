"""
FashionMNIST SimpleCNN model definition and loading utility.
"""

import torch
from torch import nn
from pathlib import Path

# FashionMNIST class labels
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

# Normalization constants (must match training)
NORMALIZE_MEAN = (0.2860,)
NORMALIZE_STD = (0.3530,)

MODEL_PATH = Path(__file__).parent / "best_fashion_mnist_model.pth"


class SimpleCNN(nn.Module):
    """Lightweight CNN for 28×28 grayscale image classification (10 classes)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(16 * 14 * 14, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))   # 1×28×28 → 16×28×28
        x = self.pool(x)                # → 16×14×14
        x = x.view(-1, 16 * 14 * 14)
        x = self.dropout(x)
        x = self.fc1(x)
        return x


def load_model(path: Path = MODEL_PATH, device: str = "cpu") -> SimpleCNN:
    """Load trained weights and return the model in eval mode."""
    model = SimpleCNN()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model
