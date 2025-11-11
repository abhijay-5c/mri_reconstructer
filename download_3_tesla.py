#!/usr/bin/env python3
"""
Download and unpack 3 T MRI studies listed in 3_tesla_images_mri.csv.

Each row is expected to contain at least two columns:
    id, study_iuid

For every entry we create /home/ai-user/mri_image_reconstructor/3_tesla_cases/<id>
and place the downloaded ZIP (dicom.zip) plus its extracted contents inside.
Existing ZIPs are skipped so interrupted runs can resume without redownloading.
"""

from __future__ import annotations

import csv
import ssl
import sys
import zipfile
from pathlib import Path
from typing import Iterable, Tuple
from urllib.request import urlopen

WORKSPACE = Path("/home/ai-user/mri_image_reconstructor")
CSV_PATH = WORKSPACE / "3_tesla_images_mri.csv"
OUTPUT_DIR = WORKSPACE / "3_tesla_cases"
DOWNLOAD_TEMPLATE = "https://api.5cnetwork.com/dicom/download/{study_iuid}"
ZIP_NAME = "dicom.zip"


def iter_rows(csv_path: Path) -> Iterable[Tuple[str, str]]:
    """Yield (case_id, study_iuid) from the CSV, skipping incomplete rows."""
    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"id", "study_iuid"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")
        for row in reader:
            case_id = (row.get("id") or "").strip()
            study_iuid = (row.get("study_iuid") or "").strip()
            if not case_id or not study_iuid:
        continue
            yield case_id, study_iuid


def download_zip(url: str, destination: Path, ssl_context: ssl.SSLContext) -> None:
    """Stream the remote ZIP and write it to `destination`."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, context=ssl_context) as response, destination.open("wb") as fh:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)


def extract_zip(zip_path: Path, target_dir: Path) -> None:
    """Extract the DICOM archive into `target_dir`."""
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(target_dir)


def main() -> int:
    if not CSV_PATH.exists():
        print(f"CSV not found: {CSV_PATH}", file=sys.stderr)
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ssl_context = ssl.create_default_context()

    for case_id, study_iuid in iter_rows(CSV_PATH):
        case_dir = OUTPUT_DIR / case_id
        zip_path = case_dir / ZIP_NAME
        url = DOWNLOAD_TEMPLATE.format(study_iuid=study_iuid)

        case_dir.mkdir(parents=True, exist_ok=True)

        if zip_path.exists():
            print(f"[skip] {case_id}: {ZIP_NAME} already exists")
        else:
            print(f"[download] {case_id}: {url}")
            try:
                download_zip(url, zip_path, ssl_context)
            except Exception as exc:  # pragma: no cover - depends on network
                print(f"[error] {case_id}: download failed ({exc})")
                zip_path.unlink(missing_ok=True)
        continue

        # Extract ZIP contents (re-extract each run to ensure completeness)
        try:
            extract_zip(zip_path, case_dir)
            print(f"[ok] {case_id}: extracted into {case_dir}")
        except zipfile.BadZipFile as exc:
            print(f"[error] {case_id}: invalid ZIP ({exc}); removing file")
            zip_path.unlink(missing_ok=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())