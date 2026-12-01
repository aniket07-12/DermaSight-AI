"""
DermaSight AI - Inference Engine
------------------------------------------------------------
Single-image inference for the final app. Reuses the EXACT same
preprocessing, metadata encoding and model-loading code used during
training/evaluation, so app predictions match the evaluated pipeline:

    Full ensemble = soft-vote (mean of softmax) over
        MobileNetV2 + ResNet50 + InceptionV3 + Metadata-only MLP
    (same as src/evaluation/evaluate_full_ensemble.py)

Also provides: top-k differential, Grad-CAM per CNN, and a
confidence / referral assessment.
"""

from __future__ import annotations

import sys
import os
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import CLASS_NAMES, get_transforms  # noqa: E402
from src.data.metadata_dataset import (  # noqa: E402
    LOCALIZATION_CATEGORIES, METADATA_DIM, SEX_CATEGORIES, encode_metadata,
)
from src.evaluation.gradcam import GradCAM, overlay_heatmap_on_image  # noqa: E402
from src.models.metadata_only_model import MetadataOnlyModel  # noqa: E402
from src.models.model_factory import build_model  # noqa: E402

SAVED_MODELS_DIR = Path(
    os.environ.get(
        "DERMASIGHT_MODEL_DIR",
        str(Path(tempfile.gettempdir()) / "dermasight_models")
    )
)

MODEL_BASE_URL = (
    "https://github.com/aniket07-12/DermaSight-AI/"
    "releases/download/v1.0"
)

MODEL_FILES = [
    "mobilenet_v2_best.pth",
    "resnet50_best.pth",
    "inception_v3_best.pth",
    "metadata_only_best.pth",
]


def download_models():
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for filename in MODEL_FILES:
        destination = SAVED_MODELS_DIR / filename

        if destination.exists() and destination.stat().st_size > 0:
            continue

        url = f"{MODEL_BASE_URL}/{filename}"
        temporary_file = destination.with_suffix(".pth.part")

        try:
            print(f"Downloading {filename}...")

            request = urllib.request.Request(
                url,
                headers={"User-Agent": "DermaSight-AI"}
            )

            with urllib.request.urlopen(request, timeout=60) as response:
                with open(temporary_file, "wb") as output:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)

            if temporary_file.stat().st_size == 0:
                raise ValueError("Downloaded file is empty")

            temporary_file.replace(destination)
            print(f"Downloaded: {filename}")

        except Exception as exc:
            temporary_file.unlink(missing_ok=True)
            raise FileNotFoundError(
                f"Could not download {filename} from GitHub Release: {exc}"
            ) from exc
CNN_ARCHITECTURES = ["mobilenet_v2", "resnet50", "inception_v3"]
ARCH_LABELS = {
    "mobilenet_v2": "MobileNetV2",
    "resnet50": "ResNet-50",
    "inception_v3": "InceptionV3",
}

# ---------------------------------------------------------------- classes
CLASS_INFO = {
    "akiec": ("Actinic keratosis / Bowen's disease", "premalignant"),
    "bcc":   ("Basal cell carcinoma", "malignant"),
    "bkl":   ("Benign keratosis-like lesion", "benign"),
    "df":    ("Dermatofibroma", "benign"),
    "mel":   ("Melanoma", "malignant"),
    "nv":    ("Melanocytic nevus (mole)", "benign"),
    "vasc":  ("Vascular lesion", "benign"),
}
# Same grouping used by src/evaluation/metrics.py
MALIGNANT_CLASSES = {"mel", "bcc", "akiec"}

# --------------------------------------------- decision-support thresholds
# HEURISTIC, not calibrated. The ensemble averages in a weak metadata model
# so its probabilities are intentionally soft. Tune on the validation set.
HIGH_CONF_P, HIGH_CONF_MARGIN = 0.70, 0.30
MOD_CONF_P, MOD_CONF_MARGIN = 0.50, 0.15
MALIGNANT_MASS_ALERT = 0.35


@dataclass
class Assessment:
    level: str            # "urgent" | "refer" | "routine"
    confidence: str       # "High" | "Moderate" | "Low"
    headline: str
    reasons: list = field(default_factory=list)


@dataclass
class Prediction:
    probs: np.ndarray                 # ensemble probabilities [7]
    member_probs: dict                # name -> probs [7] (3 CNNs + metadata)
    top: list                         # [(code, name, kind, prob), ...]
    malignant_mass: float
    models_agree: bool
    assessment: Assessment


class DermaEngine:
    def __init__(self, device: str | None = None):
        download_models()
        self.device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
        self.cnns = {
        a: self._load_cnn(a) for a in CNN_ARCHITECTURES
    }
        self.meta = self._load_meta()
        self.transforms = {a: get_transforms("test", a) for a in CNN_ARCHITECTURES}

    # ------------------------------------------------------------ loading
    def _load_cnn(self, arch):
        path = SAVED_MODELS_DIR / f"{arch}_best.pth"
        if not path.exists():
            raise FileNotFoundError(f"Missing trained model: {path}")
        model = build_model(arch, pretrained=False)
        model.load_state_dict(torch.load(path, map_location=self.device))
        return model.to(self.device).eval()

    def _load_meta(self):
        path = SAVED_MODELS_DIR / "metadata_only_best.pth"
        if not path.exists():
            raise FileNotFoundError(f"Missing trained model: {path}")
        model = MetadataOnlyModel(metadata_dim=METADATA_DIM)
        model.load_state_dict(torch.load(path, map_location=self.device))
        return model.to(self.device).eval()

    # ---------------------------------------------------------- inference
    def predict(self, image: Image.Image, age, sex: str, localization: str,
                top_k: int = 3) -> Prediction:
        image = image.convert("RGB")
        member = {}
        with torch.no_grad():
            for arch, model in self.cnns.items():
                x = self.transforms[arch](image).unsqueeze(0).to(self.device)
                member[arch] = F.softmax(model(x), dim=1)[0].cpu().numpy()
            meta = torch.from_numpy(
                encode_metadata(age if age is not None else np.nan, sex, localization)
            ).unsqueeze(0).to(self.device)
            member["metadata"] = F.softmax(self.meta(meta), dim=1)[0].cpu().numpy()

        # Soft voting over all 4 members - identical to evaluate_full_ensemble.py
        probs = np.mean(list(member.values()), axis=0)

        order = np.argsort(probs)[::-1]
        top = [(CLASS_NAMES[i], *CLASS_INFO[CLASS_NAMES[i]], float(probs[i]))
               for i in order[:top_k]]
        # top item layout: (code, full_name, kind, prob)

        mal_mass = float(sum(probs[CLASS_NAMES.index(c)] for c in MALIGNANT_CLASSES))
        cnn_votes = {int(np.argmax(member[a])) for a in CNN_ARCHITECTURES}
        agree = len(cnn_votes) == 1

        return Prediction(probs, member, top, mal_mass, agree,
                          self._assess(probs, order, mal_mass, agree))

    # --------------------------------------------------------- assessment
    @staticmethod
    def _assess(probs, order, mal_mass, agree) -> Assessment:
        p1, p2 = float(probs[order[0]]), float(probs[order[1]])
        margin = p1 - p2
        top_code = CLASS_NAMES[order[0]]

        if p1 >= HIGH_CONF_P and margin >= HIGH_CONF_MARGIN:
            conf = "High"
        elif p1 >= MOD_CONF_P and margin >= MOD_CONF_MARGIN:
            conf = "Moderate"
        else:
            conf = "Low"

        reasons = []
        if top_code in MALIGNANT_CLASSES:
            reasons.append("Leading differential is a malignant / premalignant class.")
        if mal_mass >= MALIGNANT_MASS_ALERT:
            reasons.append(
                f"Combined probability of malignant classes is {mal_mass:.0%}.")
        if conf == "Low":
            reasons.append("Model confidence is low - the top differentials are close.")
        if not agree:
            reasons.append("The three image models disagree on the leading diagnosis.")

        if top_code in MALIGNANT_CLASSES or mal_mass >= MALIGNANT_MASS_ALERT:
            return Assessment("urgent", conf,
                              "Specialist review recommended - malignancy cannot be excluded",
                              reasons)
        if conf == "Low" or not agree:
            return Assessment("refer", conf,
                              "Model is unsure - show to a dermatologist", reasons)
        return Assessment("routine", conf,
                          "Consistent, higher-confidence result - correlate clinically",
                          reasons or ["Models agree and no malignant signal above threshold."])

    # ----------------------------------------------------------- Grad-CAM
    def gradcam_overlays(self, image: Image.Image, class_idx: int) -> dict:
        """Grad-CAM overlay (PIL) per CNN, explaining `class_idx`."""
        image = image.convert("RGB")
        out = {}
        for arch, model in self.cnns.items():
            cam_engine = GradCAM(model, arch)
            try:
                with torch.enable_grad():
                    x = self.transforms[arch](image).unsqueeze(0).to(self.device)
                    x.requires_grad_(True)   # needed so the backward hook fires
                    cam, _ = cam_engine.generate(x, class_idx=class_idx)
                out[arch] = overlay_heatmap_on_image(image, cam)
            finally:
                cam_engine.remove_hooks()
                model.zero_grad(set_to_none=True)
        return out


def image_quality_warnings(image: Image.Image) -> list:
    """Cheap input sanity checks (not a substitute for clinical image QC)."""
    warnings = []
    w, h = image.size
    if min(w, h) < 150:
        warnings.append(f"Low resolution ({w}x{h}px) - results may be unreliable.")
    if max(w, h) / max(1, min(w, h)) > 1.6:
        warnings.append("Image is strongly non-square; it will be resized to a "
                        "square, which distorts the lesion. Crop around the lesion first.")
    arr = np.asarray(image.convert("L"), dtype=np.float32)
    if arr.std() < 12:
        warnings.append("Image has very low contrast - check focus and lighting.")
    return warnings


__all__ = ["DermaEngine", "image_quality_warnings", "CLASS_NAMES", "CLASS_INFO",
           "ARCH_LABELS", "CNN_ARCHITECTURES", "LOCALIZATION_CATEGORIES",
           "SEX_CATEGORIES", "MALIGNANT_CLASSES"]
