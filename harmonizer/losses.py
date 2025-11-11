from __future__ import annotations

import torch
import torch.nn.functional as F


def ssim3d(x: torch.Tensor, y: torch.Tensor, window_size: int = 7, eps: float = 1e-5) -> torch.Tensor:
    """
    Structural similarity index for 3D volumes.
    Assumes inputs in [0,1], shape (N, C, D, H, W).
    """
    if x.size() != y.size():
        raise ValueError("Input images must have the same dimensions.")
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    padding = window_size // 2
    channel = x.size(1)
    weight = torch.ones(channel, 1, window_size, window_size, window_size, device=x.device) / (window_size ** 3)

    mu_x = F.conv3d(x, weight, padding=padding, groups=channel)
    mu_y = F.conv3d(y, weight, padding=padding, groups=channel)

    sigma_x = F.conv3d(x * x, weight, padding=padding, groups=channel) - mu_x * mu_x
    sigma_y = F.conv3d(y * y, weight, padding=padding, groups=channel) - mu_y * mu_y
    sigma_xy = F.conv3d(x * y, weight, padding=padding, groups=channel) - mu_x * mu_y

    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
    ssim_map = numerator / (denominator + eps)
    return ssim_map.mean()


def harmonization_loss(output: torch.Tensor, target: torch.Tensor, alpha: float = 0.84) -> torch.Tensor:
    """
    Combine L1 and SSIM losses. alpha weights SSIM (higher alpha => more SSIM influence).
    """
    l1 = F.l1_loss(output, target)
    ssim_val = ssim3d(output, target)
    return (1 - alpha) * l1 + alpha * (1 - ssim_val)

