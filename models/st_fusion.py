import torch
import torch.nn as nn


class STFusion(nn.Module):
    """Reconstructed Swin-Transformer/SAM feature fusion block.

    It combines channel descriptors (average and max pooling), a
    multiplicative interaction path, concatenation, and residual refinement.
    Exact internal dimensions of the paper's unpublished implementation
    are not available; this is an explicit engineering reconstruction.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)
        
        self.channel_gate = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

        self.product_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, swin_feature, sam_feature):
        avg = torch.cat(
            [swin_feature.mean((2, 3), keepdim=True),
             sam_feature.mean((2, 3), keepdim=True)], dim=1
        )
        mx = torch.cat(
            [swin_feature.amax((2, 3), keepdim=True),
             sam_feature.amax((2, 3), keepdim=True)], dim=1
        )
        gate = self.channel_gate(avg + mx)
        product = self.product_conv(swin_feature * sam_feature)
        fused = torch.cat(
            [swin_feature * gate, sam_feature * gate, product], dim=1
        )
        return self.activation(self.refine(fused) + swin_feature + sam_feature)
