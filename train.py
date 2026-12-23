
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix

from models.hybrid_model import HybridMedicalModel


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_DIR = os.path.join(BASE_DIR, "datasets", "train")
VALID_DIR = os.path.join(BASE_DIR, "datasets", "valid")
TEST_DIR = os.path.join(BASE_DIR, "datasets", "test")

WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(WEIGHTS_DIR, "best_model.pth")

IMAGE_SIZE = 224
BATCH_SIZE = 2
EPOCHS = 20
LEARNING_RATE = 0.0001
PRINT_EVERY = 25

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60, flush=True)
print("HYBRID MEDICAL IMAGE DETECTION TRAINING", flush=True)
print("=" * 60, flush=True)
print("Device:", DEVICE, flush=True)


# ============================================================
# 2. IMAGE TRANSFORMS
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

evaluation_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 3. CHECK DATASET FOLDERS
# ============================================================

for folder in [TRAIN_DIR, VALID_DIR, TEST_DIR]:
    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"Dataset folder not found: {folder}"
        )

    if not os.listdir(folder):
        raise RuntimeError(
            f"Dataset folder is empty: {folder}"
        )


# ============================================================
# 4. LOAD DATASETS
# ============================================================

print("\nLoading datasets...", flush=True)

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

valid_dataset = datasets.ImageFolder(
    VALID_DIR,
    transform=evaluation_transform
)

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=evaluation_transform
)

class_names = train_dataset.classes
class_to_idx = train_dataset.class_to_idx

if len(class_names) < 2:
    raise ValueError("At least two classes are required.")

if valid_dataset.class_to_idx != class_to_idx:
    raise ValueError("Training and validation class folders do not match.")

if test_dataset.class_to_idx != class_to_idx:
    raise ValueError("Training and testing class folders do not match.")

print("\nClasses:", class_names, flush=True)
print("Class mapping:", class_to_idx, flush=True)

print("Training images:", len(train_dataset), flush=True)
print("Validation images:", len(valid_dataset), flush=True)
print("Testing images:", len(test_dataset), flush=True)


# ============================================================
# 5. CREATE DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("\nData loaders created successfully.", flush=True)
print("Training batches:", len(train_loader), flush=True)
print("Validation batches:", len(valid_loader), flush=True)
print("Testing batches:", len(test_loader), flush=True)


# ============================================================
# 6. INITIALIZE HYBRID MODEL
# ============================================================

print("\nInitializing ResNet-50 + DWT + Attention model...", flush=True)

model = HybridMedicalModel(
    num_classes=len(class_names),
    pretrained=True
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)

best_val_accuracy = 0.0

print("Model initialized successfully.", flush=True)


# ============================================================
# 7. VALIDATION FUNCTION
# ============================================================

def evaluate(model, data_loader):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in data_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    average_loss = total_loss / total
    accuracy = (correct / total) * 100

    return average_loss, accuracy


# ============================================================
# 8. TRAINING LOOP
# ============================================================

print("\nStarting training...", flush=True)

for epoch in range(EPOCHS):

    epoch_start = time.time()

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    print(
        f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========",
        flush=True
    )

    for batch_index, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)

        total += labels.size(0)
        correct += (predictions == labels).sum().item()

        if (
            (batch_index + 1) % PRINT_EVERY == 0
            or (batch_index + 1) == len(train_loader)
        ):
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Batch {batch_index + 1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}",
                flush=True
            )

    train_loss = running_loss / total
    train_accuracy = (correct / total) * 100

    print("\nValidating model...", flush=True)

    val_loss, val_accuracy = evaluate(model, valid_loader)

    scheduler.step(val_loss)

    epoch_time = time.time() - epoch_start

    print("\n---------- EPOCH RESULTS ----------", flush=True)
    print(f"Training Loss      : {train_loss:.4f}", flush=True)
    print(f"Training Accuracy  : {train_accuracy:.2f}%", flush=True)
    print(f"Validation Loss    : {val_loss:.4f}", flush=True)
    print(f"Validation Accuracy: {val_accuracy:.2f}%", flush=True)
    print(f"Epoch Time         : {epoch_time / 60:.2f} minutes", flush=True)

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_to_idx": class_to_idx,
                "class_names": class_names,
                "image_size": IMAGE_SIZE,
                "best_val_accuracy": best_val_accuracy
            },
            BEST_MODEL_PATH
        )

        print("\nBEST MODEL SAVED SUCCESSFULLY!", flush=True)
        print("Saved location:", BEST_MODEL_PATH, flush=True)

    print(
        f"\nCompleted epoch: {epoch + 1}/{EPOCHS}",
        flush=True
    )


# ============================================================
# 9. LOAD BEST MODEL
# ============================================================

print("\nLoading best saved model...", flush=True)

if not os.path.exists(BEST_MODEL_PATH):
    raise FileNotFoundError(
        "Best model was not saved. Training did not complete successfully."
    )

checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

print("Best model loaded successfully.", flush=True)
print(
    f"Best validation accuracy: "
    f"{checkpoint['best_val_accuracy']:.2f}%",
    flush=True
)


# ============================================================
# 10. FINAL TESTING
# ============================================================

print("\nEvaluating on test dataset...", flush=True)

test_loss, test_accuracy = evaluate(model, test_loader)

print("\n========== FINAL TEST RESULTS ==========", flush=True)
print(f"Test Loss     : {test_loss:.4f}", flush=True)
print(f"Test Accuracy : {test_accuracy:.2f}%", flush=True)


# ============================================================
# 11. CLASSIFICATION REPORT
# ============================================================

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.tolist())

print("\nClassification Report:", flush=True)

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    ),
    flush=True
)

print("\nConfusion Matrix:", flush=True)
print(
    confusion_matrix(all_labels, all_predictions),
    flush=True
)

print("\n" + "=" * 60, flush=True)
print("TRAINING AND TESTING COMPLETED SUCCESSFULLY!", flush=True)
print("Best model:", BEST_MODEL_PATH, flush=True)
print("=" * 60, flush=True)
