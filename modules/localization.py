
import os
import cv2
import numpy as np

from PIL import Image

from modules.gradcam import generate_gradcam_data


def create_localization(image_path, threshold_ratio=0.65):

    original, cam, predicted_class = generate_gradcam_data(
        image_path
    )

    height, width = original.shape[:2]

    # Create mask from the actual Grad-CAM activation map
    threshold_value = float(cam.max()) * threshold_ratio

    mask = np.uint8(
        cam >= threshold_value
    ) * 255

    # Remove small isolated activation areas
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Create red overlay for high-activation areas
    output = cv2.cvtColor(
        original,
        cv2.COLOR_RGB2BGR
    )

    red_overlay = np.zeros_like(output)
    red_overlay[:, :, 2] = 255

    highlighted = cv2.addWeighted(
        output,
        0.65,
        red_overlay,
        0.35,
        0
    )

    mask_boolean = mask > 0

    output[mask_boolean] = highlighted[mask_boolean]

    # Draw contours around highlighted areas
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        output,
        contours,
        -1,
        (0, 255, 255),
        2
    )

    base_dir = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    output_dir = os.path.join(
        base_dir,
        "outputs",
        "localized"
    )

    os.makedirs(output_dir, exist_ok=True)

    if isinstance(image_path, Image.Image):
        filename = "uploaded_image"
    else:
        filename = os.path.splitext(
            os.path.basename(image_path)
        )[0]

    output_path = os.path.join(
        output_dir,
        f"{filename}_localized.jpg"
    )

    success = cv2.imwrite(output_path, output)

    if not success:
        raise RuntimeError("Unable to save localization image.")

    return output_path
