#!/usr/bin/env python3
"""
Convert 3 T DICOM series into normalized NumPy volumes and metadata.

Usage:
    ./scripts/convert_3t_to_numpy.py \
        --cases-root /home/ai-user/mri_image_reconstructor/3_tesla_cases \
        --output-root /home/ai-user/mri_image_reconstructor/processed/3t_volumes \
        --series \"Ax T1\"

The script walks every case directory, groups DICOM files by SeriesInstanceUID,
and retains only those whose SeriesDescription matches one of the requested
series labels (string containment, case-insensitive).

For each kept series we produce:
    - <output-root>/<case_id>/<series_instance_uid>.npy  (float32 volume)
    - <output-root>/<case_id>/<series_instance_uid>.json (metadata)

Pixel data is converted using rescale intercept/slope when present, then
normalized by dividing by the 99th percentile so intensities roughly span 0–1.
Only the first matching series per case is exported unless --all-matches is set.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pydicom


@dataclass
class SeriesInfo:
    case_id: str
    series_instance_uid: str
    series_description: str
    sequence_name: str | None
    scanning_sequence: Sequence[str] | None
    sequence_variant: Sequence[str] | None
    repetition_time: float | None
    echo_time: float | None
    inversion_time: float | None
    pixel_spacing: Sequence[float] | None
    slice_thickness: float | None
    shape: Sequence[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases-root",
        type=Path,
        default=Path("/home/ai-user/mri_image_reconstructor/3_tesla_cases"),
        help="Directory containing per-case DICOM folders.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/home/ai-user/mri_image_reconstructor/processed/3t_volumes"),
        help="Destination root for NumPy volumes and metadata.",
    )
    parser.add_argument(
        "--series",
        type=str,
        nargs="+",
        required=True,
        help="One or more substrings to match SeriesDescription (case-insensitive).",
    )
    parser.add_argument(
        "--all-matches",
        action="store_true",
        help="Export every matching series per case instead of just the first.",
    )
    return parser.parse_args()


def matches_description(targets: Sequence[str], series_description: str | None) -> bool:
    if not series_description:
        return False
    desc = series_description.lower()
    return any(t.lower() in desc for t in targets)


def group_dicom_files(case_dir: Path) -> Dict[str, List[Path]]:
    grouped: Dict[str, List[Path]] = defaultdict(list)
    for root, _, files in os.walk(case_dir):
        for name in files:
            if not name.lower().endswith(".dcm"):
                continue
            path = Path(root) / name
            try:
                ds = pydicom.dcmread(path, stop_before_pixels=True)
            except Exception:
                continue
            series_uid = getattr(ds, "SeriesInstanceUID", None)
            if not series_uid:
                continue
            grouped[series_uid].append(path)
    return grouped


def load_ordered_volume(paths: Iterable[Path]) -> Tuple[np.ndarray, pydicom.dataset.Dataset]:
    slices = []
    headers = []
    for path in paths:
        ds = pydicom.dcmread(path)
        slices.append(ds.pixel_array.astype(np.float32))
        headers.append(ds)

    if not slices:
        raise ValueError("Empty DICOM series")

    # Sort by InstanceNumber (fallback ImagePositionPatient)
    sort_keys = []
    for ds in headers:
        if hasattr(ds, "InstanceNumber"):
            sort_keys.append((int(ds.InstanceNumber), ds))
        elif hasattr(ds, "ImagePositionPatient"):
            sort_keys.append((tuple(float(x) for x in ds.ImagePositionPatient), ds))
        else:
            sort_keys.append((len(sort_keys), ds))
    sorted_pairs = sorted(zip(sort_keys, slices), key=lambda item: item[0])
    sorted_headers = [pair[0][1] for pair in sorted_pairs]
    sorted_slices = [pair[1] for pair in sorted_pairs]
    volume = np.stack(sorted_slices, axis=0)

    # Apply rescale slope/intercept per slice if available
    for idx, ds in enumerate(sorted_headers):
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        if slope != 1.0 or intercept != 0.0:
            volume[idx] = volume[idx] * slope + intercept

    return volume, sorted_headers[0]


def normalize_volume(volume: np.ndarray) -> np.ndarray:
    """Normalize by 99th percentile to keep intensities in ~0-1 range."""
    vol = volume.copy()
    vol -= vol.min()
    percentile = np.percentile(vol, 99.0)
    if percentile > 0:
        vol /= percentile
    return np.clip(vol, 0.0, 1.0).astype(np.float32)


def serialize(value: Any) -> Any:
    """Convert pydicom MultiValue/DSfloat to JSON-safe structures."""
    if isinstance(value, (list, tuple)):
        return [serialize(v) for v in value]
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    # pydicom MultiValue inherits from list but repr differently, so convert explicitly
    try:
        import pydicom.multival

        if isinstance(value, pydicom.multival.MultiValue):
            return [serialize(v) for v in list(value)]
    except Exception:
        pass
    if isinstance(value, (np.generic, np.ndarray)):
        return np.asarray(value).tolist()
    if value == "":
        return None
    return value


def extract_series(
    case_id: str,
    series_uid: str,
    paths: List[Path],
    header: pydicom.dataset.Dataset,
) -> SeriesInfo:
    return SeriesInfo(
        case_id=case_id,
        series_instance_uid=series_uid,
        series_description=getattr(header, "SeriesDescription", ""),
        sequence_name=getattr(header, "SequenceName", None),
        scanning_sequence=getattr(header, "ScanningSequence", None),
        sequence_variant=getattr(header, "SequenceVariant", None),
        repetition_time=float(getattr(header, "RepetitionTime", 0.0) or 0.0) or None,
        echo_time=float(getattr(header, "EchoTime", 0.0) or 0.0) or None,
        inversion_time=float(getattr(header, "InversionTime", 0.0) or 0.0) or None,
        pixel_spacing=getattr(header, "PixelSpacing", None),
        slice_thickness=float(getattr(header, "SliceThickness", 0.0) or 0.0) or None,
        shape=list(paths[0].shape) if hasattr(paths[0], "shape") else None,  # placeholder
    )


def main() -> int:
    args = parse_args()
    cases_root: Path = args.cases_root
    output_root: Path = args.output_root

    if not cases_root.exists():
        print(f"Cases root not found: {cases_root}")
        return 1

    output_root.mkdir(parents=True, exist_ok=True)
    targets = args.series

    total_cases = 0
    exported_series = 0

    for case_dir in sorted(cases_root.iterdir()):
        if not case_dir.is_dir():
            continue
        case_id = case_dir.name
        grouped = group_dicom_files(case_dir)
        if not grouped:
            continue
        total_cases += 1

        matches = []
        for series_uid, paths in grouped.items():
            sample_header = pydicom.dcmread(paths[0], stop_before_pixels=True)
            description = getattr(sample_header, "SeriesDescription", "")
            if matches_description(targets, description):
                matches.append((series_uid, paths))

        if not matches:
            continue

        # only keep first match unless asked to export all
        if not args.all_matches:
            matches = matches[:1]

        case_output_dir = output_root / case_id
        case_output_dir.mkdir(parents=True, exist_ok=True)

        for series_uid, paths in matches:
            try:
                volume, header = load_ordered_volume(paths)
            except Exception as exc:
                print(f"[error] {case_id} {series_uid}: failed to load volume ({exc})")
                continue

            normalized = normalize_volume(volume)
            volume_path = case_output_dir / f"{series_uid}.npy"
            metadata_path = case_output_dir / f"{series_uid}.json"

            np.save(volume_path, normalized)

            metadata = {
                "case_id": case_id,
                "series_instance_uid": series_uid,
                "series_description": serialize(getattr(header, "SeriesDescription", "")),
                "sequence_name": serialize(getattr(header, "SequenceName", None)),
                "scanning_sequence": serialize(getattr(header, "ScanningSequence", None)),
                "sequence_variant": serialize(getattr(header, "SequenceVariant", None)),
                "repetition_time": serialize(getattr(header, "RepetitionTime", None)),
                "echo_time": serialize(getattr(header, "EchoTime", None)),
                "inversion_time": serialize(getattr(header, "InversionTime", None)),
                "pixel_spacing": serialize(getattr(header, "PixelSpacing", None)),
                "slice_thickness": serialize(getattr(header, "SliceThickness", None)),
                "shape": list(normalized.shape),
                "source_files": [str(p.relative_to(case_dir)) for p in sorted(paths)],
            }

            with metadata_path.open("w") as fh:
                json.dump(metadata, fh, indent=2)

            exported_series += 1
            print(f"[ok] {case_id}: saved {volume_path.name} ({metadata['series_description']})")

    print(f"Processed {total_cases} cases, exported {exported_series} series.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

