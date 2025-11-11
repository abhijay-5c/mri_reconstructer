from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if residual.shape != out.shape:
            residual = residual
        out = self.relu(out + residual if residual.shape == out.shape else out)
        return out


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        return self.conv(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_ch * 2, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # pad if necessary due to odd dimensions
        diff_z = skip.size(2) - x.size(2)
        diff_y = skip.size(3) - x.size(3)
        diff_x = skip.size(4) - x.size(4)
        x = F.pad(
            x,
            [diff_x // 2, diff_x - diff_x // 2,
             diff_y // 2, diff_y - diff_y // 2,
             diff_z // 2, diff_z - diff_z // 2],
        )
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class HarmonizationUNet(nn.Module):
    """
    Residual 3D UNet for MRI harmonization (1.5 T -> 3 T).

    Input:  (N, 1, D, H, W) synthetic 1.5 T volume
    Output: (N, 1, D, H, W) harmonized volume matching 3 T target
    """

    def __init__(self, channels: Sequence[int] | None = None):
        super().__init__()
        if channels is None:
            channels = (32, 64, 128, 256, 512)
        c1, c2, c3, c4, c5 = channels

        self.inc = ConvBlock(1, c1)
        self.down1 = DownBlock(c1, c2)
        self.down2 = DownBlock(c2, c3)
        self.down3 = DownBlock(c3, c4)
        self.down4 = DownBlock(c4, c5)

        self.up1 = UpBlock(c5, c4)
        self.up2 = UpBlock(c4, c3)
        self.up3 = UpBlock(c3, c2)
        self.up4 = UpBlock(c2, c1)
        self.outc = nn.Conv3d(c1, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        x = self.outc(x)
        x = torch.sigmoid(x)
        return x

