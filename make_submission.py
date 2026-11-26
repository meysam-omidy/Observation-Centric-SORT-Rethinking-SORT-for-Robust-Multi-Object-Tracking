"""Track the TEST split with selected benchmark-matrix methods and package one
submission zip per (method, dataset) for the evaluation servers.

Tracking uses exactly the run_tracker.py arguments of run_benchmark_matrix.py's
METHODS, so test results are the same configurations as the val tables.
Sequences whose output already exists are not tracked again.

Zip layout: the result txt files (MOT format, one per sequence) at the zip root.
  MOT17: the test split only has the -FRCNN folders, but MOTChallenge expects all
         21 files, so each result is also written as -DPM and -SDP (private
         detections: identical results for the three public-detection names).
  MOT20, SportsMOT: <sequence>.txt
  DanceTrack: tracker/<sequence>.txt (its CodaLab requires a folder named "tracker")
Check the layout against each server's submission instructions before uploading.

By default the results are linearly interpolated over gaps < 20 frames
(interpolation.py, OC-SORT's published post-processing) before zipping, for
every method alike; --no_interpolate zips the raw tracker output instead.
The raw outputs under outputs/ are never modified.

Writes <RESULTS_ROOT>/submissions/<method>_<dataset>_<detector>.zip.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from interpolation import interpolate_file
from run_benchmark_matrix import DETECTORS, METHODS, RESULTS_ROOT, ROOT

DATASETS_DIR = Path("C:/Projects/.Datasets")
DEFAULT_METHODS = (
    "method_3_fixed_kf_ocsort_r",
    "method_3_fixed_kf_calibrated_pooled",
    "method_3_paper_hybrid_q7_ocsort_r",
    "method_3_paper_hybrid_q7_ocsort_r_boxexp1_lost",
)
DEFAULT_DATASETS = ("MOT17", "MOT20", "DanceTrack", "SportsMOT")


def test_sequences(dataset: str) -> list[str]:
    return sorted(p.name for p in (DATASETS_DIR / dataset / "test").iterdir() if p.is_dir())


def track(method: str, dataset: str, detector: str) -> Path:
    tracker_name = f"test_{method}_{dataset.lower()}_{detector.lower()}"
    out_dir = ROOT / "outputs" / tracker_name
    missing = [s for s in test_sequences(dataset) if not (out_dir / f"{s}.txt").exists()]
    if missing:
        print(f"tracking {tracker_name}: {len(missing)} sequence(s)", flush=True)
        command = [sys.executable, "run_tracker.py", "--dataset", dataset, "--split", "test",
                   "--detector_name", detector, "--tracker_name", tracker_name,
                   "--seqs", *missing, *METHODS[method]]
        subprocess.run(command, cwd=ROOT, check=True)
    else:
        print(f"reusing {tracker_name}", flush=True)
    return out_dir


def package(method: str, dataset: str, detector: str, out_dir: Path, interpolated: bool = True) -> Path:
    suffix = "" if interpolated else "_raw"
    zip_path = RESULTS_ROOT / "submissions" / f"{method}_{dataset.lower()}_{detector.lower()}{suffix}.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    count = added = 0
    with (tempfile.TemporaryDirectory() as scratch,
          zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive):
        for seq in test_sequences(dataset):
            result = out_dir / f"{seq}.txt"
            if not result.exists():
                raise FileNotFoundError(result)
            if interpolated:
                target = Path(scratch) / f"{seq}.txt"
                added += interpolate_file(result, target)
                result = target
            names = [seq]
            if dataset == "MOT17":
                stem = seq.rsplit("-", 1)[0]
                names = [f"{stem}-{detection_set}" for detection_set in ("DPM", "FRCNN", "SDP")]
            # DanceTrack's CodaLab wants the txt files inside a folder named "tracker".
            folder = "tracker/" if dataset == "DanceTrack" else ""
            for name in names:
                archive.write(result, f"{folder}{name}.txt")
                count += 1
    print(f"  {zip_path.name}: {count} files" + (f", {added} interpolated rows" if interpolated else ""),
          flush=True)
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--methods", nargs="*", default=list(DEFAULT_METHODS), choices=list(METHODS),
                        metavar="METHOD")
    parser.add_argument("--datasets", nargs="*", default=list(DEFAULT_DATASETS))
    parser.add_argument("--detector", default=DETECTORS[0])
    parser.add_argument("--package_only", action="store_true",
                        help="only zip existing outputs, do not track")
    parser.add_argument("--no_interpolate", action="store_true",
                        help="zip the raw tracker output (default: linear gap interpolation)")
    args = parser.parse_args()
    for dataset in args.datasets:
        for method in args.methods:
            tracker_name = f"test_{method}_{dataset.lower()}_{args.detector.lower()}"
            out_dir = (ROOT / "outputs" / tracker_name if args.package_only
                       else track(method, dataset, args.detector))
            package(method, dataset, args.detector, out_dir, interpolated=not args.no_interpolate)


if __name__ == "__main__":
    main()
