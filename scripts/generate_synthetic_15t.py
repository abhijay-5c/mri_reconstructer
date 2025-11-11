#!/usr/bin/env python3
"""
Create synthetic 1.5 T style volumes from processed 3 T NumPy arrays.

For every reference volume (.npy) under --source-root, the script generates
N degraded variants that mimic lower SNR/resolution typical of 1.5 T scans.
Outputs are written to a mirrored directory tree under --output-root, along
with JSON metadata describing the degradation parameters that were applied.

Example:
    ./scripts/generate_synthetic_15t.py \\
        --source-root /home/ai-user/mri_image_reconstructor/processed/3t_volumes \\
        --output-root /home/ai-user/mri_image_reconstructor/processed/synthetic_15t \\
        --num-variants 3
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np


@dataclass
class DegradationConfig:
    blur_sigma: float
    noise_level: float
    downsample_factor: float


DEFAULT_SOURCE = Path("/home/ai-user/mri_image_reconstructor/processed/3t_volumes")
DEFAULT_TARGET = Path("/home/ai-user/mri_image_reconstructor/processed/synthetic_15t")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Directory containing reference 3 T volumes (.npy + .json metadata).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_TARGET,
        help="Destination root to store synthetic 1.5 T variants.",
    )
    parser.add_argument(
        "--num-variants",
        type=int,
        default=2,
        help="Number of degraded variants to create per volume.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--blur-range",
        type=float,
        nargs=2,
        default=(0.6, 1.5),
        metavar=("MIN", "MAX"),
        help="Gaussian blur sigma range (voxels).",
    )
    parser.add_argument(
        "--noise-range",
        type=float,
        nargs=2,
        default=(0.03, 0.08),
        metavar=("MIN", "MAX"),
        help="Rician noise level range (fraction of signal dynamic range).",
    )
    parser.add_argument(
        "--downsample-range",
        type=float,
        nargs=2,
        default=(1.0, 1.4),
        metavar=("MIN", "MAX"),
        help="In-plane downsample factor range; 1.0 means no downsampling.",
    )
    return parser.parse_args()


def sample_config(args: argparse.Namespace) -> DegradationConfig:
    blur_sigma = random.uniform(*args.blur_range)
    noise_level = random.uniform(*args.noise_range)
    downsample_factor = random.uniform(*args.downsample_range)
    return DegradationConfig(blur_sigma, noise_level, downsample_factor)


def gaussian_blur(volume: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return volume
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(volume, sigma=sigma, mode="reflect")


def rician_noise(volume: np.ndarray, noise_level: float, rng: np.random.Generator) -> np.ndarray:
    if noise_level <= 0.0:
        return volume
    # scale noise to dynamic range of the volume
    dynamic = volume.max() - volume.min()
    sigma = noise_level * dynamic
    noise_real = rng.normal(scale=sigma, size=volume.shape)
    noise_imag = rng.normal(scale=sigma, size=volume.shape)
    return np.sqrt((volume + noise_real) ** 2 + noise_imag**2)


def downsample(volume: np.ndarray, factor: float) -> np.ndarray:
    if factor <= 1.0 + 1e-6:
        return volume
    from scipy.ndimage import zoom

    scale = (1.0 / factor, 1.0 / factor, 1.0) if volume.ndim == 3 else tuple(
        1.0 / factor for _ in range(volume.ndim)
    )
    # downsample then upsample back to original shape to keep dimensions
    low_res = zoom(volume, zoom=scale, order=1)
    restored = zoom(low_res, zoom=np.array(volume.shape) / np.array(low_res.shape), order=1)
    return restored


def degrade(volume: np.ndarray, config: DegradationConfig, rng: np.random.Generator) -> np.ndarray:
    degraded = gaussian_blur(volume, sigma=config.blur_sigma)
    degraded = downsample(degraded, factor=config.downsample_factor)
    degraded = rician_noise(degraded, noise_level=config.noise_level, rng=rng)
    # Renormalize to original min/max range
    degraded = degraded - degraded.min()
    max_val = degraded.max()
    if max_val > 0:
        degraded = degraded / max_val
    return degraded.astype(np.float32)


def iter_volumes(source_root: Path) -> Iterable[Tuple[Path, Path]]:
    for case_dir in sorted(source_root.iterdir()):
        if not case_dir.is_dir():
            continue
        for npy_path in case_dir.glob("*.npy"):
            metadata_path = npy_path.with_suffix(".json")
            yield npy_path, metadata_path


def main() -> int:
    args = parse_args()
    if not args.source_root.exists():
        print(f"Source root not found: {args.source_root}")
        return 1

    args.output_root.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    generated = 0
    for npy_path, metadata_path in iter_volumes(args.source_root):
        case_dir = npy_path.parent
        case_id = case_dir.name
        target_case_dir = args.output_root / case_id
        target_case_dir.mkdir(parents=True, exist_ok=True)

        volume = np.load(npy_path)
        try:
            with metadata_path.open() as fh:
                metadata = json.load(fh)
        except FileNotFoundError:
            metadata = {}

        for variant in range(args.num_variants):
            config = sample_config(args)
            degraded = degrade(volume, config, rng)
            basename = f"{npy_path.stem}_synthetic_{variant:02d}"
            out_npy = target_case_dir / f"{basename}.npy"
            out_json = target_case_dir / f"{basename}.json"

            np.save(out_npy, degraded)

            metadata_out: Dict[str, object] = {
                "source_case": case_id,
                "source_series": metadata.get("series_instance_uid", npy_path.stem),
                "variant_index": variant,
                "blur_sigma": config.blur_sigma,
                "noise_level": config.noise_level,
                "downsample_factor": config.downsample_factor,
                "source_metadata": metadata,
            }
            with out_json.open("w") as fh:
                json.dump(metadata_out, fh, indent=2)

            generated += 1
            print(f"[synthetic] {case_id}: {out_npy.name}")

    print(f"Generated {generated} synthetic volumes under {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

