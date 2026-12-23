import os
import shutil
import random

random.seed(42)

REAL_DIR = "dataset/Real"
FAKE_DIR = "dataset/Fake"

TRAIN_REAL = "datasets/train/Real"
TRAIN_FAKE = "datasets/train/Fake"

VALID_REAL = "datasets/valid/Real"
VALID_FAKE = "datasets/valid/Fake"

TEST_REAL = "datasets/test/Real"
TEST_FAKE = "datasets/test/Fake"

folders = [
    TRAIN_REAL, TRAIN_FAKE,
    VALID_REAL, VALID_FAKE,
    TEST_REAL, TEST_FAKE
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

real_images = os.listdir(REAL_DIR)[:4675]
fake_images = os.listdir(FAKE_DIR)

random.shuffle(real_images)
random.shuffle(fake_images)

def split_and_copy(images, source, train_dir, valid_dir, test_dir):

    n = len(images)

    train_end = int(0.7 * n)
    valid_end = int(0.85 * n)

    train = images[:train_end]
    valid = images[train_end:valid_end]
    test = images[valid_end:]

    for img in train:
        shutil.copy2(
            os.path.join(source, img),
            os.path.join(train_dir, img)
        )

    for img in valid:
        shutil.copy2(
            os.path.join(source, img),
            os.path.join(valid_dir, img)
        )

    for img in test:
        shutil.copy2(
            os.path.join(source, img),
            os.path.join(test_dir, img)
        )

split_and_copy(
    real_images,
    REAL_DIR,
    TRAIN_REAL,
    VALID_REAL,
    TEST_REAL
)

split_and_copy(
    fake_images,
    FAKE_DIR,
    TRAIN_FAKE,
    VALID_FAKE,
    TEST_FAKE
)

print("Dataset Split Completed")