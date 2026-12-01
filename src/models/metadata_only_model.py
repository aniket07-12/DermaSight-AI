"""
Skin Lesion Classifier — Metadata-Only Model
----------------------------------------------------
Ye model SIRF patient metadata (age, sex, lesion location) dekh ke
predict karta hai — koi image nahi. Akele ye kamzor hoga (metadata
itna informative nahi jitni image hai), lekin ensemble ka 4th member
banke, ye "clinical context" wala signal add karega jo teeno CNN
models ke paas nahi hai — unhone sirf image dekhi hai.

Chhota model hai, training bahut fast hogi (koi image processing nahi,
sirf numbers).
"""

import torch.nn as nn


class MetadataOnlyModel(nn.Module):
    def __init__(self, metadata_dim: int, num_classes: int = 7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(metadata_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, metadata):
        return self.net(metadata)
