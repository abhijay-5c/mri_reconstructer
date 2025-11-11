#!/usr/bin/env python3
"""
Run HarmonizationUNet inference on 1.5 2T DICOM cases.

Example:
    python scripts/run_harmonizer_inference.py \
        --case-dir /home/ai-user/mri_image_reconstructor/1_5_tesla_cases/4294892 \
        --checkpoint /home/ai-user/mri_image_reconstructor/runs/harmonizer_v1/final_model.pt \
        --output-dir /home/ai-user/mri_image_reconstructor/outputs/harmonizer \
        --save-npy

Outputs include an enhanced DICOM series (always) and, optionally, a NumPy
volume plus per-slice TIFF previews.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pydicom
import tifffile
import torch
from pydicom.uid import generate_uid
from tqdm import tqdm
import sys

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.append(str(SRC_ROOT))

from harmonizer.model import HarmonizationUNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, required=True, help="Directory containing 1.5 2T DICOM slices.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to harmonizer checkpoint (.pt).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save outputs.")
    parser.add_argument("--save-npy", action="store_true", help="Also save the enhanced volume as NPY/TIFF.")
    return parser.parse_args()


def load_dicom_series(case_dir: Path) -> Tuple[np.ndarray, List[pydicom.dataset.FileDataset], List[np.dtype]]:
    dicom_paths: List[Path] = []
    for root, _, files in os.walk(case_dir):
        for name in files:
            if name.lower().endswith(".dcm"):
                dicom_paths.append(Path(root) / name)
    if not dicom_paths:
        raise RuntimeError(f"No DICOM files found under {case_dir}")

    grouped: dict[tuple[int, int], List[Tuple[pydicom.dataset.FileDataset, np.ndarray, np.dtype]]] = {}
    for path in dicom_paths:
        ds = pydicom.dcmread(path, force=True)
        raw = ds.pixel_array
        dtype = raw.dtype
        arr = raw.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept
        shape = arr.shape if arr.ndim == 2 else arr.squeeze().shape
        if len(shape) != 2:
            continue
        grouped.setdefault(shape, []).append((ds, arr.reshape(shape), dtype))

    if not grouped:
        raise RuntimeError(f"No usable slices found under {case_dir}")

    target_shape, slices = max(grouped.items(), key=lambda item: len(item[1]))

    def sort_key(item):
        ds = item[0]
        if hasattr(ds, "InstanceNumber"):
            return int(ds.InstanceNumber)
        if hasattr(ds, "ImagePositionPatient"):
            return float(ds.ImagePositionPatient[2])
        return 0

    slices.sort(key=sort_key)
    volume = np.stack([item[1] for item in slices], axis=0).astype(np.float32)
    datasets = [item[0] for item in slices]
    dtypes = [item[2] for item in slices]
    return volume, datasets, dtypes


def normalize_volume(volume: np.ndarray) -> Tuple[np.ndarray, float, float]:
    vol = volume.copy()
    vmin = vol.min()
    vol -= vmin
    scale = np.percentile(vol, 99.0)
    if scale <= 0:
        scale = vol.max()
    if scale <= 0:
        scale = 1.0
    vol = np.clip(vol / scale, 0.0, 1.0)
    return vol.astype(np.float32), vmin, scale


def denormalize(volume: np.ndarray, vmin: float, scale: float) -> np.ndarray:
    vol = volume * scale + vmin
    return vol


def save_dicom_series(
    volume: np.ndarray,
    datasets: List[pydicom.dataset.FileDataset],
    dtypes: List[np.dtype],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    series_uid = generate_uid()

    for idx, (slice_img, ds, dtype) in enumerate(zip(volume, datasets, dtypes)):
        out_ds = ds.copy()
        img = slice_img - slice_img.min()
        vmax = img.max()
        if vmax > 0:
            img /= vmax
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            pixel = np.clip(img * info.max, 0, info.max).round().astype(dtype)
        else:
            pixel = img.astype(dtype)

        out_ds.PixelData = pixel.tobytes()
        out_ds.SeriesInstanceUID = series_uid
        desc = getattr(out_ds, "SeriesDescription", "Harmonizer Enhanced")
        out_ds.SeriesDescription = f"{desc} Harmonizer"
        out_ds.InstanceNumber = idx + 1
        out_ds.RescaleSlope = 1
        out_ds.RescaleIntercept = 0
        out_path = output_dir / f"slice_{idx:03d}.dcm"
        out_ds.save_as(out_path)


def save_volume(volume: np.ndarray, output_dir: Path, base_name: str) -> None:
    npy_path = output_dir / f"{base_name}_harmonizer.npy"
    np.save(npy_path, volume)
    tiff_dir = output_dir / f"{base_name}_slices"
    tiff_dir.mkdir(parents=True, exist_ok=True)
    for idx, slice_img in enumerate(volume):
        img = slice_img - slice_img.min()
        vmax = img.max()
        if vmax > 0:
            img = img / vmax
        tifffile.imwrite(tiff_dir / f"slice_{idx:03d}.tif", (img * 65535).astype(np.uint16))


def load_model(checkpoint: Path) -> HarmonizationUNet:
    model = HarmonizationUNet()
    state = torch.load(checkpoint, map_location="cpu")
    if "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state, strict=False)
    return model


def main() -> None:
    args = parse_args()
    volume_raw, datasets, dtypes = load_dicom_series(args.case_dir)
    volume_norm, vmin, scale = normalize_volume(volume_raw)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint).to(device)
    model.eval()

    with torch.no_grad():
        tensor = torch.from_numpy(volume_norm).unsqueeze(0).unsqueeze(0).to(device)
        output = model(tensor).squeeze(0).squeeze(0).cpu().numpy()

    output_denorm = denormalize(output, vmin, scale)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dicom_dir = args.output_dir / f"{args.case_dir.name}_dicom"
    save_dicom_series(output_denorm, datasets, dtypes, dicom_dir)

    if args.save_npy:
        save_volume(output_denorm, args.output_dir, args.case_dir.name)

    print(f"Inference complete. Enhanced DICOM saved to {dicom_dir}")


if __name__ == "__main__":
    main()
