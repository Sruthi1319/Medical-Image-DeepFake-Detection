import cv2
import os
import random
import numpy as np

real_dir = "dataset/Real"
fake_dir = "dataset/Fake"

os.makedirs(fake_dir, exist_ok=True)

for file in os.listdir(real_dir):

    path = os.path.join(real_dir, file)

    img = cv2.imread(path)

    if img is None:
        continue

    choice = random.randint(1, 4)

    if choice == 1:
        img = cv2.GaussianBlur(img, (15,15), 0)

    elif choice == 2:
        noise = np.random.normal(0, 25, img.shape)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)

    elif choice == 3:
        img = cv2.convertScaleAbs(img, alpha=1.5, beta=20)

    else:
        h, w = img.shape[:2]
        cv2.circle(
            img,
            (w//2, h//2),
            30,
            (255,255,255),
            -1
        )

    cv2.imwrite(
        os.path.join(fake_dir, file),
        img
    )

print("Fake image generation completed!")