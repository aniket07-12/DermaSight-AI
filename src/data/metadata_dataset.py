"""
Skin Lesion Classifier — Metadata-Fusion Dataset
------------------------------------------------------
Real doctors sirf photo nahi dekhte — patient ki age, lesion kahan hai
(face vs back vs scalp), sex, ye sab factor karte hain diagnosis mein.
Ye dataset image ke saath ye structured clinical metadata bhi deta hai,
taaki model dono signals use kar sake — jaisa asli clinical practice
mein hota hai.

Metadata preprocessing:
    - age: numeric hai, normalize karte hain (0-1 range mein, /90 se
      kyunki dataset mein max age ~85-90 hai)
    - sex: categorical (male/female/unknown) — one-hot encoding
    - localization: categorical (~15 body locations) — one-hot encoding

IMPORTANT: One-hot encoding categories FIXED honi chahiye (train time
pe jo categories dekhi, wahi hardcode karni hain) — nahi toh agar test
set mein koi naya category aaye jo train mein nahi thi, ya train/test
mein columns ka order alag ho jaaye, model confuse ho jaayega. Isliye
hum saari possible categories explicitly list karte hain, dataset se
dynamically nahi nikaalte.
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

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# HAM10000 mein ye exact categories hain (dataset documentation se) —
# hardcode kiya hai taaki train/test mein consistent rahe
SEX_CATEGORIES = ["male", "female", "unknown"]
LOCALIZATION_CATEGORIES = [
    "back", "lower extremity", "trunk", "upper extremity", "abdomen",
    "face", "chest", "foot", "unknown", "neck", "scalp", "hand",
    "ear", "genital", "acral",
]

MAX_AGE = 90.0  # normalization ke liye

# Metadata vector ka total size — ye fusion model banate waqt bhi
# chahiye hoga, isliye yahan se import karke use karna
METADATA_DIM = 1 + len(SEX_CATEGORIES) + len(LOCALIZATION_CATEGORIES)  # age + sex + location


def encode_metadata(age: float, sex: str, localization: str) -> np.ndarray:
    """Ek row ke metadata ko fixed-size numeric vector mein convert karta hai."""
    # Age: missing ho sakti hai (humne pehle dekha tha 57 rows mein)
    if pd.isna(age):
        age_norm = 0.5  # missing ke liye neutral/average value
    else:
        age_norm = min(age / MAX_AGE, 1.0)

    sex_vec = np.zeros(len(SEX_CATEGORIES))
    sex_clean = str(sex).lower() if not pd.isna(sex) else "unknown"
    if sex_clean in SEX_CATEGORIES:
        sex_vec[SEX_CATEGORIES.index(sex_clean)] = 1.0
    else:
        sex_vec[SEX_CATEGORIES.index("unknown")] = 1.0

    loc_vec = np.zeros(len(LOCALIZATION_CATEGORIES))
    loc_clean = str(localization).lower() if not pd.isna(localization) else "unknown"
    if loc_clean in LOCALIZATION_CATEGORIES:
        loc_vec[LOCALIZATION_CATEGORIES.index(loc_clean)] = 1.0
    else:
        loc_vec[LOCALIZATION_CATEGORIES.index("unknown")] = 1.0

    return np.concatenate([[age_norm], sex_vec, loc_vec]).astype(np.float32)


def build_image_path_lookup(data_root: Path) -> dict:
    lookup = {}
    for part in ["HAM10000_images_part_1", "HAM10000_images_part_2"]:
        folder = data_root / part
        for img_path in folder.glob("*.jpg"):
            lookup[img_path.stem] = img_path
    return lookup


def get_transforms(split: str, architecture: str) -> transforms.Compose:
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
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


class HAM10000MetadataDataset(Dataset):
    """Image + metadata dono return karta hai, saath mein label."""

    def __init__(self, splits_csv_path: Path, data_root: Path, split: str,
                 architecture: str = "mobilenet_v2"):
        df = pd.read_csv(splits_csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.image_lookup = build_image_path_lookup(data_root)
        self.transform = get_transforms(split, architecture)

        missing = [
            img_id for img_id in self.df["image_id"]
            if img_id not in self.image_lookup
        ]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images nahi mili.")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.image_lookup[row["image_id"]]

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        metadata = encode_metadata(row["age"], row["sex"], row["localization"])
        metadata = torch.from_numpy(metadata)

        label = CLASS_TO_IDX[row["dx"]]
        return image, metadata, label
