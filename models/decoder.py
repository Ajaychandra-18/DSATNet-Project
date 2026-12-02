import torch
import torch.nn as nn
import torch.nn.functional as F

from .block.Drop import DropBlock2D


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size,
                      padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels=128):
        super().__init__()
        self.branches = nn.ModuleList([
            ConvBNReLU(in_channels, out_channels, 1, 0),
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=2,
                          dilation=2, bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
            ),
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=4,
                          dilation=4, bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
            ),
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=6,
                          dilation=6, bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
            ),
        ])
        self.project = ConvBNReLU(out_channels * 4, out_channels, 1, 0)

    def forward(self, x):
        return self.project(torch.cat([branch(x) for branch in self.branches], 1))


class FPNASPPDecoder(nn.Module):
    def __init__(self, channels=128, num_classes=2, drop_prob=0.05):
        super().__init__()
        self.aspp = ASPP(channels, channels)
        self.lateral = nn.ModuleList([
            ConvBNReLU(channels, channels, 1, 0) for _ in range(3)
        ])
        self.smooth = nn.ModuleList([
            ConvBNReLU(channels, channels) for _ in range(3)
        ])
        self.drop = DropBlock2D(drop_prob=drop_prob, block_size=5)
        self.head = nn.Sequential(
            ConvBNReLU(channels, channels // 2),
            nn.Dropout2d(0.1),
            nn.Conv2d(channels // 2, num_classes, kernel_size=1),
        )

    def forward(self, features, output_size):
        # features are ordered from highest spatial resolution to lowest.
        p = [None] * 4
        p[3] = self.aspp(features[3])
        for i in (2, 1, 0):
            up = F.interpolate(p[i + 1], size=features[i].shape[-2:],
                               mode="bilinear", align_corners=False)
            p[i] = self.smooth[i](self.lateral[i](features[i]) + up)
        x = self.drop(p[0])
        logits = self.head(x)
        return F.interpolate(logits, size=output_size,
                              mode="bilinear", align_corners=False)
