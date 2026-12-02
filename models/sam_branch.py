from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class SAMBranch(nn.Module):
    """Frozen official SAM ViT-B image encoder.

    Input is RGB float in [0, 1], shape Bx3xHxW.
    SAM expects 1024x1024 RGB values in [0, 255], followed by its own
    pixel mean/std normalization.
    """
    def __init__(self, checkpoint, model_type="vit_b", image_size=1024):
        super().__init__()
        checkpoint = str(checkpoint)
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(
                "SAM checkpoint not found: "
                f"{checkpoint}\nDownload sam_vit_b_01ec64.pth and set "
                "SAM_CHECKPOINT in train.py."
            )

        try:
            from segment_anything import sam_model_registry
        except ImportError as exc:
            raise ImportError(
                "Install the official SAM package with:\n"
                "python -m pip install "
                "git+https://github.com/facebookresearch/segment-anything.git"
            ) from exc

        sam = sam_model_registry[model_type](checkpoint=checkpoint)
        self.image_encoder = sam.image_encoder
        self.register_buffer(
            "pixel_mean",
            torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.image_size = int(image_size)

        # Freeze every SAM image-encoder parameter as requested.
        for parameter in self.image_encoder.parameters():
            parameter.requires_grad = False
        self.image_encoder.eval()

        # The prompt encoder and mask decoder are not used in this feature
        # extraction design.
        del sam

    def train(self, mode=True):
        # Keep the SAM encoder in eval mode even when the whole model trains.
        super().train(mode)
        self.image_encoder.eval()
        return self

    @torch.no_grad()
    def forward(self, x):
        x = F.interpolate(
            x, size=(self.image_size, self.image_size),
            mode="bilinear", align_corners=False
        )
        x = x * 255.0
        x = (x - self.pixel_mean) / self.pixel_std
        embedding = self.image_encoder(x)
        return embedding
