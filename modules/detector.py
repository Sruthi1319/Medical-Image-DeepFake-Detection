
import os
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms

from models.hybrid_model import HybridMedicalModel


# =====================================
# 1. MODEL CONFIGURATION
# =====================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "weights",
    "best_model.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 224


# =====================================
# 2. IMAGE PREPROCESSING
# =====================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =====================================
# 3. LOAD TRAINED MODEL
# =====================================

model = None
class_names = None


def load_model():

    global model, class_names

    if model is not None:
        return model

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. "
            "Please finish training first."
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    model = HybridMedicalModel(
        num_classes=len(class_names),
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print("Hybrid ResNet-50 model loaded successfully.")

    return model


# =====================================
# 4. PREDICT SINGLE IMAGE
# =====================================

def predict_image(image_path):

    loaded_model = load_model()

    if isinstance(image_path, Image.Image):
        image = image_path.convert("RGB")
    else:
        image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = loaded_model(image_tensor)

        probabilities = F.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

    label = class_names[predicted_index.item()]
    confidence = float(confidence.item())

    return label, confidence


# =====================================
# 5. PREDICT MULTIPLE IMAGES
# =====================================

def predict_multiple_images(image_paths):

    results = []

    for image_path in image_paths:

        try:
            label, confidence = predict_image(image_path)

            results.append({
                "image": getattr(
                    image_path, "name", str(image_path)
                ),
                "prediction": label,
                "confidence": round(confidence * 100, 2),
                "status": "Success"
            })

        except Exception as error:

            results.append({
                "image": getattr(
                    image_path, "name", str(image_path)
                ),
                "prediction": "Error",
                "confidence": 0.0,
                "status": str(error)
            })

    return results
