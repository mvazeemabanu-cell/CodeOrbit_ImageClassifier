"""
CodeOrbit Tech - AI Internship
Task 3: Image Classification Using a Pretrained Model (PyTorch version)

How it works (summary):
1. We use MobileNetV2, a small model already trained on ImageNet
   (about 1.4 million images, 1000 categories) - we do NOT train anything.
2. Each image is resized and normalized to the format the model expects.
3. The model looks at the image and gives a score for each of the
   1000 categories. Softmax converts the scores into percentages.
4. We display the top 3 predicted labels with their confidence.
"""

import os

import torch
from PIL import Image
from torchvision import models
from torchvision.models import MobileNet_V2_Weights

# Folder that contains our sample images (keep the dataset small: 3-6 images)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_FOLDER = os.path.join(BASE_DIR, "images")
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")


def load_model():
    """Load the pretrained MobileNetV2 model (downloads weights the first time)."""
    print("Loading pretrained MobileNetV2 model...")
    weights = MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)
    model.eval()                          # evaluation mode (no training)
    preprocess = weights.transforms()     # resize + normalize, as the model expects
    labels = weights.meta["categories"]   # the 1000 category names
    return model, preprocess, labels


def classify_image(model, preprocess, labels, path):
    """Return the top 3 (label, confidence) pairs for one image."""
    img = Image.open(path).convert("RGB")      # open the image
    batch = preprocess(img).unsqueeze(0)       # prepare it and add batch dimension

    with torch.no_grad():                      # no training, so no gradients needed
        output = model(batch)

    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top3 = torch.topk(probabilities, 3)

    results = []
    for score, index in zip(top3.values, top3.indices):
        results.append((labels[index.item()], score.item() * 100))
    return results


def main():
    if not os.path.isdir(IMAGE_FOLDER):
        print(f"Folder not found: {IMAGE_FOLDER}")
        print("Create a folder named 'images' next to this file and add a few pictures.")
        return

    files = [f for f in os.listdir(IMAGE_FOLDER) if f.lower().endswith(VALID_EXTENSIONS)]
    if not files:
        print("No images found. Add some .jpg or .png files to the 'images' folder.")
        return

    model, preprocess, labels = load_model()

    print("\n=== Image Classification Results ===")
    for name in sorted(files):
        path = os.path.join(IMAGE_FOLDER, name)
        results = classify_image(model, preprocess, labels, path)

        print(f"\nImage: {name}")
        for rank, (label, percent) in enumerate(results, start=1):
            print(f"  {rank}. {label} - {percent:.1f}%")

        print(f"  --> Predicted label: {results[0][0]}")


if __name__ == "__main__":
    main()
