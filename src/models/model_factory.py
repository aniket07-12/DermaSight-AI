"""
Skin Lesion Classifier — Model Factory
-------------------------------------------
Ek hi jagah se kisi bhi pretrained architecture ko load karke, uska
final classifier layer replace karke, 7-class skin-lesion classifier
bana dete hain. Isse training script generic reh sakta hai — naya
model try karna ho toh bas naam badalna hai.

Har architecture ka final layer alag naam/structure ka hota hai
(torchvision ki apni design choices), isliye har ek ko explicitly
handle karna padta hai.
"""

import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 7


def build_model(architecture: str, pretrained: bool = True) -> nn.Module:
    """
    Args:
        architecture: "mobilenet_v2" | "resnet50" | "inception_v3"
        pretrained: ImageNet weights se start karna hai ya random se
                   (hamesha True rahega humare project mein — transfer
                   learning hi karna hai)

    Returns:
        Model jiska final layer NUM_CLASSES (7) output deta hai
    """
    weights_arg = "DEFAULT" if pretrained else None

    if architecture == "mobilenet_v2":
        model = models.mobilenet_v2(weights=weights_arg)
        # MobileNetV2 ka classifier: Sequential(Dropout, Linear(1280, 1000))
        # Sirf last Linear layer replace karna hai
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)

    elif architecture == "resnet50":
        model = models.resnet50(weights=weights_arg)
        # ResNet ka final layer "fc" naam se hota hai
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, NUM_CLASSES)

    elif architecture == "inception_v3":
        # transform_input=False zaroori hai — default (True) internally
        # ek extra normalization apply karta hai jo assume karta hai input
        # [-1,1] range mein hai. Hum already ImageNet mean/std se
        # normalize kar rahe hain (dataset.py mein), isliye default se
        # double-normalization ho jaata, jo model ke input distribution
        # ko distort kar deta hai. Ye ek well-known torchvision gotcha
        # hai InceptionV3 ke saath.
        model = models.inception_v3(weights=weights_arg, aux_logits=True, transform_input=False)
        # InceptionV3 ke DO output heads hote hain training ke waqt
        # (main + auxiliary — auxiliary ek regularization trick hai,
        # gradient flow behtar karta hai deep network mein). Dono
        # replace karne padte hain.
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, NUM_CLASSES)
        aux_in_features = model.AuxLogits.fc.in_features
        model.AuxLogits.fc = nn.Linear(aux_in_features, NUM_CLASSES)

    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    return model


def get_input_size(architecture: str) -> int:
    """Har architecture ka expected input image size — InceptionV3
    baaki sab se alag hai (299 vs 224). Ye function dataset.py mein
    use hoti hai transforms banate waqt."""
    if architecture == "inception_v3":
        return 299
    return 224


def freeze_backbone(model: nn.Module, architecture: str) -> None:
    """
    Sirf naya classifier head trainable rakhta hai, baaki saara
    pretrained backbone freeze kar deta hai. Training ke Phase A
    (warm-up) mein use hota hai — fast aur memory-efficient, naya
    classifier ko pehle "settle" hone deta hai bina pretrained
    features ko disturb kiye.
    """
    for param in model.parameters():
        param.requires_grad = False

    # Sirf final classifier layer(s) ko unfreeze karo
    if architecture == "mobilenet_v2":
        for param in model.classifier[1].parameters():
            param.requires_grad = True
    elif architecture == "resnet50":
        for param in model.fc.parameters():
            param.requires_grad = True
    elif architecture == "inception_v3":
        for param in model.fc.parameters():
            param.requires_grad = True
        for param in model.AuxLogits.fc.parameters():
            param.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    """Phase B (fine-tuning) ke liye — poora model trainable bana do."""
    for param in model.parameters():
        param.requires_grad = True
