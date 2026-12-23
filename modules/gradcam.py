
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image

from modules.detector import load_model, transform, DEVICE


def generate_gradcam_data(image_path, target_class=None):

    model = load_model()
    model.eval()

    if isinstance(image_path, Image.Image):
        original = image_path.convert("RGB")
    else:
        original = Image.open(image_path).convert("RGB")

    original_array = np.array(original)
    height, width = original_array.shape[:2]

    input_tensor = transform(original).unsqueeze(0).to(DEVICE)

    activations = []
    gradients = []

    target_layer = model.resnet.layer4[-1]

    def forward_hook(module, inputs, output):
        activations.append(output)
        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    hook = target_layer.register_forward_hook(forward_hook)

    try:
        model.zero_grad(set_to_none=True)

        with torch.enable_grad():

            output = model(input_tensor)

            predicted_class = output.argmax(dim=1).item()

            if target_class is None:
                target_class = predicted_class

            if not 0 <= target_class < output.shape[1]:
                raise ValueError("Invalid target class index.")

            score = output[:, target_class].sum()
            score.backward()

            if not activations or not gradients:
                raise RuntimeError(
                    "Grad-CAM activation or gradient not captured."
                )

            activation = activations[0].detach()
            gradient = gradients[0].detach()

            weights = torch.mean(
                gradient,
                dim=(2, 3),
                keepdim=True
            )

            cam = torch.sum(
                weights * activation,
                dim=1
            )

            cam = F.relu(cam)[0].cpu().numpy()

        cam = cam - cam.min()

        if cam.max() > 0:
            cam = cam / cam.max()

        cam = cv2.resize(
            cam,
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )

        return original_array, cam, predicted_class

    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)


def create_heatmap(image_path, target_class=None):

    original_array, cam, predicted_class = generate_gradcam_data(
        image_path,
        target_class
    )

    height, width = original_array.shape[:2]

    heatmap = np.uint8(cam * 255)

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    original_bgr = cv2.cvtColor(
        original_array,
        cv2.COLOR_RGB2BGR
    )

    overlay = cv2.addWeighted(
        original_bgr,
        0.55,
        heatmap,
        0.45,
        0
    )

    base_dir = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    output_dir = os.path.join(
        base_dir,
        "outputs",
        "heatmaps"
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
        f"{filename}_gradcam.jpg"
    )

    success = cv2.imwrite(output_path, overlay)

    if not success:
        raise RuntimeError("Unable to save Grad-CAM image.")

    return output_path
