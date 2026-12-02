import torch
import torch.nn as nn
import torch.nn.functional as F


class DropBlock2D(nn.Module):
    """Spatial DropBlock regularization with a configurable drop probability."""
    def __init__(self, drop_prob=0.0, block_size=5):
        super().__init__()
        self.drop_prob = float(drop_prob)
        self.block_size = int(block_size)

    def forward(self, x):
        if not self.training or self.drop_prob <= 0.0:
            return x

        b, c, h, w = x.shape
        block = min(self.block_size, h, w)
        gamma = self.drop_prob * (h * w) / (
            block * block * max((h - block + 1) * (w - block + 1), 1)
        )
        seed = (torch.rand((b, c, h, w), device=x.device) < gamma).float()
        mask = 1.0 - F.max_pool2d(
            seed, kernel_size=block, stride=1, padding=block // 2
        )
        mask = mask[:, :, :h, :w]
        keep = mask.sum().clamp_min(1.0)
        return x * mask * (mask.numel() / keep)


def dropblock_step(model, step=None):
    """Compatibility hook for the original training script.

    This reconstruction uses a fixed DropBlock probability, so no schedule
    update is required. Kept to preserve the original train.py interface.
    """
    return None
