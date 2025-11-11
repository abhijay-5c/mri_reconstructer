from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SampleInfo:
    synthetic_path: Path
    target_path: Path
    metadata: dict


def list_samples(
    synthetic_root: Path,
    target_root: Path,
    include_cases: Optional[Sequence[str]] = None,
) -> List[SampleInfo]:
    synthetic_root = synthetic_root.expanduser().resolve()
    target_root = target_root.expanduser().resolve()
    samples: List[SampleInfo] = []

    for case_dir in sorted(synthetic_root.iterdir()):
        if not case_dir.is_dir():
            continue
        case_id = case_dir.name
        if include_cases and case_id not in include_cases:
            continue
        for npy_path in sorted(case_dir.glob("*.npy")):
            meta_path = npy_path.with_suffix(".json")
            if not meta_path.exists():
                continue
            with meta_path.open() as fh:
                metadata = json.load(fh)
            source_series = metadata.get("source_series") or npy_path.stem.split("_synthetic")[0]
            target_path = target_root / case_id / f"{source_series}.npy"
            if not target_path.exists():
                continue
            samples.append(SampleInfo(npy_path, target_path, metadata))
    return samples


def default_patch_size(volume_shape: Sequence[int]) -> Tuple[int, int, int]:
    d, h, w = volume_shape
    patch_d = min(32, d)
    patch_h = min(192, h)
    patch_w = min(192, w)
    return patch_d, patch_h, patch_w


def random_crop(volume: np.ndarray, patch: Tuple[int, int, int], pad: bool = True) -> np.ndarray:
    while volume.ndim > 3:
        volume = volume[0]
    while volume.ndim < 3:
        volume = volume[np.newaxis, ...]
    d, h, w = volume.shape
    pd, ph, pw = patch

    if pad:
        if d < pd:
            pad_before = (pd - d) // 2
            pad_after = pd - d - pad_before
            volume = np.pad(volume, ((pad_before, pad_after), (0, 0), (0, 0)), mode="reflect")
            d = volume.shape[0]
        if h < ph:
            pad_before = (ph - h) // 2
            pad_after = ph - h - pad_before
            volume = np.pad(volume, ((0, 0), (pad_before, pad_after), (0, 0)), mode="reflect")
            h = volume.shape[1]
        if w < pw:
            pad_before = (pw - w) // 2
            pad_after = pw - w - pad_before
            volume = np.pad(volume, ((0, 0), (0, 0), (pad_before, pad_after)), mode="reflect")
            w = volume.shape[2]

    if pd >= d and ph >= h and pw >= w:
        return volume
    zd = random.randint(0, max(d - pd, 0)) if pd < d else 0
    yh = random.randint(0, max(h - ph, 0)) if ph < h else 0
    xw = random.randint(0, max(w - pw, 0)) if pw < w else 0
    return volume[zd:zd + pd, yh:yh + ph, xw:xw + pw]


class HarmonizationDataset(Dataset):
    def __init__(
        self,
        synthetic_root: Path,
        target_root: Path,
        samples: Optional[Sequence[SampleInfo]] = None,
        patch_size: Optional[Tuple[int, int, int]] = None,
        augment: bool = True,
    ):
        self.synthetic_root = synthetic_root
        self.target_root = target_root
        self._samples = list(samples) if samples is not None else list_samples(synthetic_root, target_root)
        if not self._samples:
            raise ValueError("No synthetic-target pairs found.")
        self.patch_size = patch_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self._samples[idx]
        synthetic = np.load(sample.synthetic_path).astype(np.float32)
        target = np.load(sample.target_path).astype(np.float32)

        if synthetic.ndim == 2:
            synthetic = synthetic[np.newaxis, ...]
        if target.ndim == 2:
            target = target[np.newaxis, ...]

        if self.patch_size is None:
            patch = default_patch_size(synthetic.shape)
        else:
            patch = self.patch_size

        synthetic_patch = random_crop(synthetic, patch, pad=True)
        target_patch = random_crop(target, patch, pad=True)

        if self.augment:
            synthetic_patch, target_patch = self.apply_augmentation(synthetic_patch, target_patch)

        synthetic_tensor = torch.from_numpy(synthetic_patch[None, ...])  # add channel dim
        target_tensor = torch.from_numpy(target_patch[None, ...])

        return {
            "input": synthetic_tensor,
            "target": target_tensor,
            "metadata": {
                "case_id": sample.metadata.get("source_case") if isinstance(sample.metadata, dict) else None,
                "source_series": sample.metadata.get("source_series") if isinstance(sample.metadata, dict) else None,
            },
            "synthetic_path": str(sample.synthetic_path),
            "target_path": str(sample.target_path),
        }

    @staticmethod
    def apply_augmentation(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Random flips
        for axis in range(3):
            if random.random() < 0.5:
                x = np.flip(x, axis=axis).copy()
                y = np.flip(y, axis=axis).copy()
        return x, y

    @property
    def samples(self) -> List[SampleInfo]:
        return self._samples

