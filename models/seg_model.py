from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .swin_branch import SwinBranch
from .sam_branch import SAMBranch
from .st_fusion import STFusion
from .decoder import FPNASPPDecoder


class Seg_Detection(nn.Module):
    """DSATNet-inspired dual-branch segmentation model.

    Compatibility:
      - accepts the argparse Namespace used by the supplied train.py;
      - returns a tuple of logits, matching the original hybrid-loss loop.

    This is a documented reconstruction, not the authors' recovered source.
    """
    def __init__(self, opt=None, **kwargs):
        super().__init__()

        def get(name, default):
            if name in kwargs:
                return kwargs[name]
            return getattr(opt, name, default) if opt is not None else default

        sam_checkpoint = get("sam_checkpoint", "checkpoints/sam_vit_b_01ec64.pth")
        sam_model_type = get("sam_model_type", "vit_b")
        swin_name = get("swin_model_name", "swinv2_tiny_window8_256.ms_in1k")
        swin_pretrained = get("swin_pretrained", True)
        fusion_channels = int(get("fusion_channels", 128))
        num_classes = int(get("num_classes", 2))
        drop_prob = float(get("drop_prob", 0.05))

        self.swin = SwinBranch(swin_name, pretrained=swin_pretrained)
        self.sam = SAMBranch(sam_checkpoint, model_type=sam_model_type)

        self.swin_projection = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, fusion_channels, 1, bias=False),
                nn.BatchNorm2d(fusion_channels),
                nn.ReLU(inplace=True),
            )
            for c in self.swin.out_channels
        ])
        self.sam_projection = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(256, fusion_channels, 1, bias=False),
                nn.BatchNorm2d(fusion_channels),
                nn.ReLU(inplace=True),
            )
            for _ in range(4)
        ])
        self.fusion = nn.ModuleList([
            STFusion(fusion_channels) for _ in range(4)
        ])
        self.decoder = FPNASPPDecoder(
            channels=fusion_channels,
            num_classes=num_classes,
            drop_prob=drop_prob,
        )

    def forward(self, x):
        original_size = x.shape[-2:]
        swin_features = self.swin(x)

        # Frozen SAM branch. No gradients are retained for its encoder.
        with torch.no_grad():
            sam_feature = self.sam(x)

        
        fused_features = []

        for i, swin_feature in enumerate(swin_features):

            # timm Swin features may be NHWC.
            # Conv2d requires NCHW.
            expected_channels = self.swin.out_channels[i]

            if swin_feature.ndim == 4 and swin_feature.shape[-1] == expected_channels:
                swin_feature = swin_feature.permute(0, 3, 1, 2).contiguous()

            # Project Swin features to the common fusion dimension.
            swin_feature = self.swin_projection[i](swin_feature)

            # Resize SAM features to match the Swin feature resolution.
            sam_at_scale = F.interpolate(
                sam_feature,
                size=swin_feature.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

            sam_at_scale = self.sam_projection[i](sam_at_scale)

            # Fuse the two branches.
            fused_features.append(
                self.fusion[i](swin_feature, sam_at_scale)
            )


        logits = self.decoder(fused_features, output_size=original_size)
        return (logits,)
