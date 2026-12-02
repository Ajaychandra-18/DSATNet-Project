import timm
import torch.nn as nn


class SwinBranch(nn.Module):
    """Hierarchical SwinV2 feature extractor.

    timm exposes four feature maps at strides 4, 8, 16 and 32.
    """
    def __init__(self, model_name="swinv2_tiny_window8_256.ms_in1k",
                 pretrained=True):
        super().__init__()
        try:
            self.backbone = timm.create_model(
                model_name,
                pretrained=pretrained,
                features_only=True,
                out_indices=(0, 1, 2, 3),
            )
            self.model_name = model_name
        except Exception as first_error:
            # Fallback name for timm versions whose pretrained tag differs.
            fallback = "swinv2_tiny_window8_256"
            try:
                self.backbone = timm.create_model(
                    fallback,
                    pretrained=False,
                    features_only=True,
                    out_indices=(0, 1, 2, 3),
                )
                self.model_name = fallback
                print(
                    "[SwinBranch] Could not load pretrained weights for "
                    f"{model_name}: {first_error}\n"
                    f"Using {fallback} with random initialization."
                )
            except Exception:
                raise RuntimeError(
                    "Unable to construct a SwinV2 feature extractor. "
                    "Check your timm installation and available model names."
                ) from first_error

        self.out_channels = self.backbone.feature_info.channels()

    def forward(self, x):
        return self.backbone(x)
