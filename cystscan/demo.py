"""`cystscan demo`: segment and count the two open demo scans end to end.

The demo downloads two micro-CT scans and their reference masks from the
open Zenodo record https://doi.org/10.5281/zenodo.25321173, checks every file
against the md5 the record lists, segments each scan with an nnU-Net model,
counts the cysts with the published parameters and compares the result with
the reference mask (cyst Dice and cyst count).

``--count-only`` skips segmentation and counts the reference masks, which
needs no GPU and no model weights.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

from cystscan.counting import PUBLISHED_PARAMS, detect_cyst_peaks
from cystscan.segmentation import download

DEMO_DOI = "10.5281/zenodo.25321173"
DEMO_RECORD = "https://zenodo.org/records/25321173/files"

# md5 values from https://zenodo.org/api/records/25321173, files[].checksum.
DEMO_FILES: dict[str, str] = {
    "example_1_0000.nii.gz": "ceed2ad5472d89e1c435b26103f0f614",
    "example_1_mask.nii.gz": "57890ace810418f2f1622c43799f4116",
    "example_2_0000.nii.gz": "a33470aa7d21df7394a0899db9dd2878",
    "example_2_mask.nii.gz": "cf393b1f92a24e9a244a166d3e7d27a9",
}
CASES = ("example_1", "example_2")

# Cyst counts of the reference masks with the published parameters.
EXPECTED_COUNTS: dict[str, int] = {"example_1": 164, "example_2": 138}

CYST_LABEL = 2
DEFAULT_MODEL = "n20"
RESULTS_CSV = "demo_results.csv"


DOWNLOAD_ATTEMPTS = 4
_sleep = time.sleep


def _url(name: str) -> str:
    return f"{DEMO_RECORD}/{name}?download=1"


def _is_transient(exc: BaseException) -> bool:
    """A server-side (5xx) or network error, worth another attempt."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None:
        return status >= 500
    try:
        import requests
    except ImportError:
        return False
    return isinstance(exc, (requests.ConnectionError, requests.Timeout))


def _fetch(name: str, part: Path) -> None:
    """Download one file to ``part``, retrying transient errors with backoff."""
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            download._download_with_progress(_url(name), part)
            return
        except Exception as exc:
            part.unlink(missing_ok=True)
            if attempt == DOWNLOAD_ATTEMPTS or not _is_transient(exc):
                raise
            wait = 10 * attempt
            print(f"  {exc}; retrying in {wait} s "
                  f"(attempt {attempt + 1} of {DOWNLOAD_ATTEMPTS})")
            _sleep(wait)


def download_demo_data(dest: str | Path) -> dict[str, Path]:
    """Download the demo files into ``dest`` and verify their md5.

    A file already present with the right md5 is kept; one with a wrong md5
    is downloaded again. A download whose md5 does not match is deleted and
    raises RuntimeError.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, md5 in DEMO_FILES.items():
        path = dest / name
        if path.is_file() and download.file_md5(path) == md5:
            print(f"Already present and verified: {name}")
        else:
            print(f"Downloading {name} ...")
            part = path.with_name(name + ".part")
            _fetch(name, part)
            if download.file_md5(part) != md5:
                part.unlink()
                path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"checksum mismatch for {name}: the file was deleted; "
                    "run the demo again."
                )
            part.replace(path)
        paths[name] = path
    return paths


def cyst_dice(pred_path: str | Path, ref_path: str | Path) -> float:
    """Dice of the cyst label between a predicted and a reference mask."""
    import nibabel as nib
    import numpy as np

    pred = np.asanyarray(nib.load(str(pred_path)).dataobj) == CYST_LABEL
    ref = np.asanyarray(nib.load(str(ref_path)).dataobj) == CYST_LABEL
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {ref.shape}")
    total = int(pred.sum()) + int(ref.sum())
    if total == 0:
        return 1.0
    return 2.0 * int(np.logical_and(pred, ref).sum()) / total


def _run_segmentation(scan: Path, model: str, output_dir: Path, models_dir: Path) -> Path:
    from cystscan.segmentation.inference import run_inference

    return run_inference(input_scan=scan, model_name=model,
                         output_dir=output_dir, models_dir=models_dir)


def run_demo(
    workdir: str | Path = "cystscan-demo",
    model: str = DEFAULT_MODEL,
    models_dir: str | Path = "models",
    dry_run: bool = False,
    count_only: bool = False,
) -> list[dict]:
    """Download, segment, count and compare the two demo cases.

    Returns one row per case and writes them to ``workdir/demo_results.csv``.
    """
    workdir, models_dir = Path(workdir), Path(models_dir)
    data_dir = workdir / "data"

    if dry_run:
        print(f"Demo data: https://doi.org/{DEMO_DOI}")
        for name, md5 in DEMO_FILES.items():
            print(f"  {_url(name)}  md5 {md5}")
        print(f"Data folder:   {data_dir}")
        if count_only:
            print("Mode: count the reference masks only (no segmentation)")
        else:
            print(f"Model: {model} (weights in {models_dir})")
            print(f"Masks folder:  {workdir / 'masks'}")
        print(f"Results:       {workdir / RESULTS_CSV}")
        print("Dry run: nothing downloaded or written.")
        return []

    paths = download_demo_data(data_dir)
    rows: list[dict] = []
    for case in CASES:
        ref = paths[f"{case}_mask.nii.gz"]
        row = {"case_id": case, "expected_count": EXPECTED_COUNTS[case],
               "reference_count": detect_cyst_peaks(str(ref), PUBLISHED_PARAMS)}
        if not count_only:
            pred = _run_segmentation(paths[f"{case}_0000.nii.gz"], model,
                                     workdir / "masks", models_dir)
            row["predicted_count"] = detect_cyst_peaks(str(pred), PUBLISHED_PARAMS)
            row["cyst_dice"] = round(cyst_dice(pred, ref), 4)
        rows.append(row)

    _print_table(rows)
    out = workdir / RESULTS_CSV
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults saved to: {out}")
    return rows


def _print_table(rows: list[dict]) -> None:
    cols = list(rows[0])
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print()
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))
