"""
Skin Lesion Classifier — Step 3b: PyTorch Dataset + Augmentation
------------------------------------------------------------------
Ye module do cheezein deta hai:
    1. HAM10000Dataset — PyTorch Dataset class jo images load karta hai,
       transforms apply karta hai, aur (image_tensor, label) return karta hai
    2. compute_class_weights — dataset ke imbalance ko handle karne ke
       liye weights nikaalta hai, jo training ke waqt loss function mein
       use honge (taaki rare classes jaise 'df' ko model ignore na kare)

IMPORTANT FIX: Image size ab architecture-specific hai (get_input_size
model_factory se import karke) — InceptionV3 ko 299x299 chahiye, baaki
sab ko 224x224. Pehle ye hardcoded 224 tha sab ke liye, jo InceptionV3
ke liye galat tha (architecture 299x299 ke liye design hui hai).

Augmentation strategy (train split ke liye):
    - Random horizontal/vertical flip: skin lesions ki koi fixed
      "orientation" nahi hoti, isliye flip safe aur useful hai
    - Random rotation: same logic
    - Color jitter (halka): lighting/camera variation ke against
      robust banata hai model ko
    - Resize: architecture ke hisaab se (224 ya 299)
    - Normalize: ImageNet ke mean/std se, kyunki hum ImageNet-pretrained
      backbones use kar rahe hain

Val/Test split ke liye: sirf resize + normalize, koi augmentation nahi.
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.models.model_factory import get_input_size


# 7 classes — ye order FIXED hai, poore project mein consistent rakhna
# hai (training, evaluation, inference sab jagah same order chahiye)
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for name, idx in CLASS_TO_IDX.items()}

# ImageNet normalization stats — pretrained models inhi values pe
# train hue the, isliye hume bhi wahi use karne hain
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_image_path_lookup(data_root: Path) -> dict:
    """image_id -> actual file path ka mapping banata hai (images do
    alag folders mein split hain)."""
    lookup = {}
    for part in ["HAM10000_images_part_1", "HAM10000_images_part_2"]:
        folder = data_root / part
        for img_path in folder.glob("*.jpg"):
            lookup[img_path.stem] = img_path
    return lookup


def get_transforms(split: str, architecture: str = "mobilenet_v2") -> transforms.Compose:
    """Split aur architecture ke hisaab se sahi transform pipeline
    return karta hai. image_size ab architecture-specific hai."""
    image_size = get_input_size(architecture)

    if split == "train":
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:  # val, test
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


class HAM10000Dataset(Dataset):
    """
    HAM10000 ka PyTorch Dataset. splits.csv se ek specific split
    (train/val/test) ke rows filter karta hai, aur images load karta hai.
    """

    def __init__(self, splits_csv_path: Path, data_root: Path, split: str,
                 architecture: str = "mobilenet_v2"):
        df = pd.read_csv(splits_csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.image_lookup = build_image_path_lookup(data_root)
        self.transform = get_transforms(split, architecture)
        self.split = split
        self.architecture = architecture

        # Sanity check — saari images mil rahi hain kya
        missing = [
            img_id for img_id in self.df["image_id"]
            if img_id not in self.image_lookup
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} images nahi mili is split ke liye. "
                f"Examples: {missing[:5]}"
            )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.image_lookup[row["image_id"]]

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        label = CLASS_TO_IDX[row["dx"]]
        return image, label


def compute_class_weights(splits_csv_path: Path, split: str = "train") -> torch.Tensor:
    """
    Class imbalance handle karne ke liye weights nikaalta hai —
    inverse frequency method: rare classes ko zyada weight, common
    classes (jaise 'nv') ko kam weight.
    """
    df = pd.read_csv(splits_csv_path)
    train_df = df[df["split"] == split]

    class_counts = train_df["dx"].value_counts()
    total = len(train_df)

    weights = torch.zeros(len(CLASS_NAMES))
    for class_name, idx in CLASS_TO_IDX.items():
        count = class_counts.get(class_name, 0)
        if count > 0:
            weights[idx] = total / (len(CLASS_NAMES) * count)
        else:
            weights[idx] = 0.0

    return weights
