"""
Skin Lesion Classifier — Grad-CAM Explainability
------------------------------------------------------
Grad-CAM (Gradient-weighted Class Activation Mapping) batata hai model
ne image ke KIS HISSE ko dekh ke apna decision liya — "black box" ko
thoda transparent banata hai, jo clinical use ke liye zaroori hai
(doctor ko sirf label nahi, reasoning bhi dikhni chahiye).

Kaam kaise karta hai (real technique, 2017 se established, CVPR paper):
    1. Model ke aakhri convolutional layer ki activations capture karo
       (forward pass ke dauraan)
    2. Predicted class ke score se backward pass karo, us layer tak
       gradients capture karo
    3. Har channel ki "importance" nikalo (gradients ka average)
    4. Activations ko importance ke hisaab se weighted-sum karo
    5. Result ek heatmap hai — jahan zyada "hot" (red/yellow), wahan
       model ne zyada dhyan diya apna decision lene mein
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.cm as cm


def get_target_layer(model, architecture: str):
    """
    Har architecture ka "aakhri conv layer se pehle" wala target layer
    alag jagah hota hai — torchvision ki design choices ke hisaab se.
    Ye standard, well-established choices hain Grad-CAM literature mein.
    """
    if architecture == "mobilenet_v2":
        return model.features[-1]
    elif architecture == "resnet50":
        return model.layer4[-1]
    elif architecture == "inception_v3":
        return model.Mixed_7c
    else:
        raise ValueError(f"Grad-CAM target layer defined nahi hai {architecture} ke liye")


class GradCAM:
    """
    Ek model + target layer ke liye Grad-CAM generate karta hai. Hooks
    lagata hai taaki forward pass ke activations aur backward pass ke
    gradients capture ho sakein.
    """

    def __init__(self, model: torch.nn.Module, architecture: str):
        self.model = model
        self.architecture = architecture
        self.target_layer = get_target_layer(model, architecture)

        self.activations = None
        self.gradients = None

        self.forward_hook = self.target_layer.register_forward_hook(self._save_activation)
        self.backward_hook = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None):
        """
        Args:
            input_tensor: shape [1, 3, H, W] — ek single image
            class_idx: kis class ke liye explain karna hai. None hone
                       pe model ka predicted class use hota hai.

        Returns:
            cam: numpy array [H, W], 0-1 range mein normalized heatmap
            class_idx: jis class ke liye explain hua (predicted agar
                      specify nahi kiya)
        """
        self.model.zero_grad()

        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(output.argmax(dim=1).item())

        score = output[:, class_idx]
        score.backward()

        gradients = self.gradients  # [1, C, h, w]
        activations = self.activations  # [1, C, h, w]

        # Har channel ki importance = uske gradients ka spatial average
        weights = gradients.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

        # Weighted combination of activation channels
        cam = (weights * activations).sum(dim=1, keepdim=True)  # [1, 1, h, w]
        cam = F.relu(cam)  # sirf positive influence relevant hai

        # Input image size tak upscale karo
        cam = F.interpolate(
            cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()

        # Normalize 0-1 range mein (visualization ke liye)
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)  # degenerate case — sab zero

        return cam, class_idx

    def remove_hooks(self):
        """Cleanup — jab GradCAM object ki zarurat na rahe."""
        self.forward_hook.remove()
        self.backward_hook.remove()


def overlay_heatmap_on_image(original_image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """
    Grad-CAM heatmap ko original image ke upar transparently overlay
    karta hai — visual inspection ke liye. Jet colormap use karta hai
    (blue=low attention, red=high attention — standard convention).
    """
    original_resized = original_image.resize((cam.shape[1], cam.shape[0]), Image.BILINEAR)
    original_np = np.array(original_resized.convert("RGB")).astype(float) / 255.0

    heatmap = cm.jet(cam)[:, :, :3]  # RGBA -> RGB

    overlaid = (1 - alpha) * original_np + alpha * heatmap
    overlaid = np.clip(overlaid, 0, 1)

    return Image.fromarray((overlaid * 255).astype(np.uint8))
