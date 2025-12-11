import json
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


# -------------------------------
# DEVICE PICKER (CPU/GPU/MPS)
# -------------------------------
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_device()
print("Using device:", DEVICE)


# -------------------------------
# PATH TO YOUR TRAINED MODEL
# -------------------------------
MODEL_PATH = Path("models/best_model.pt")

# CIFAR-10 CLASS NAMES
CIFAR10_CLASSES: List[str] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


# -------------------------------
# Build a fresh ResNet18
# (same shape as the one you trained)
# -------------------------------
def build_model(num_classes: int = 10) -> nn.Module:
    model = models.resnet18(weights=None)  # we load our own weights
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


# -------------------------------
# Load your trained brain
# -------------------------------
def load_trained_model() -> nn.Module:
    model = build_model(num_classes=len(CIFAR10_CLASSES))
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model


# -------------------------------
# Prepare an image for prediction
# -------------------------------
def get_inference_transform():
    return transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2023, 0.1994, 0.2010)
        ),
    ])


# -------------------------------
# Predict one image
# -------------------------------
@torch.no_grad()
def predict_image(image_path: str):
    model = load_trained_model()
    transform = get_inference_transform()

    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    outputs = model(tensor)
    probs = torch.softmax(outputs, dim=1)

    confidence, pred_idx = torch.max(probs, 1)
    class_name = CIFAR10_CLASSES[pred_idx.item()]

    result = {
        "class_index": int(pred_idx),
        "class_name": class_name,
        "confidence": float(confidence.item()),
    }

    print(json.dumps(result, indent=2))
    return result


# -------------------------------
# Command-line support
# -------------------------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python infer.py path/to/image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    predict_image(image_path)
