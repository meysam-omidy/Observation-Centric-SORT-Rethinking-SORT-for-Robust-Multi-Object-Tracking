"""Calibration of the Kalman innovations of the paper's noise models.

Step 1 (--track): reruns each method in CALIBRATION_METHODS with the exact
run_benchmark_matrix.py arguments plus --record_innovations, under the tracker
name calib_<method>_<dataset>.  Recording does not change the tracking output;
it saves one record per KF update to outputs/<tracker>/innovations/<seq>.npz.
Sequences whose records already exist are not tracked again.

Step 2 (always): matches each update's detection to ground truth (IoU >= 0.5)
and keeps the updates whose GT identity is the track's majority identity, so
wrong associations do not count against a noise model.  To compare models on
the same measurements, the metrics are computed on the (sequence, frame, GT id)
updates that every analysed method has in common.

For a calibrated filter the normalized innovation squared (NIS) of the 4-D
measurement follows chi-square(4):
  median NIS 3.357, coverage of the p-quantile = p, standardized variance 1.
Reported per method and dataset:
  ece       mean |coverage(p) - p| over p = 0.1 .. 0.9 (0 = perfectly calibrated)
  sharp_*   median predicted std relative to object size: sqrt(S_xx + S_yy) / box
            diagonal (pos) and sqrt(S_ss) / box area (area); smaller = tighter
  cov68/95  share of updates inside the 68.27% / 95% chi-square region
  median_nis, nll (median Gaussian innovation negative log-likelihood, lower is
  better), cov95_x/y/s/r (per-dimension 95% coverage of the standardized
  innovation, chi-square(1)), cov95_reacq (coverage of updates after a gap of
  2+ frames) and fixed_r_share (updates that used the KF's fixed R, which is
  also the fallback of a learned model before its track has a learned R).
All statistics are quantile based because a few area innovations are orders of
magnitude larger than their predicted variance and would dominate any mean.

Paired significance: per val sequence, the same statistics on that sequence's
common updates (median NLL, ECE, |cov95 - 0.95|), compared between the learned
hybrid and each other method with a paired bootstrap CI of the mean difference and
a Wilcoxon signed-rank test, per dataset and pooled over datasets.  Sequences with
fewer than MIN_SEQUENCE_UPDATES common updates are skipped.

--detector runs/analyses another detector's detections (default YOLOXx-ft, the
one every noise model was fitted or trained on).  Other detectors use tracker
names calib_<method>_<dataset>_<detector> and write to calibration/<detector>/.
The noise models are used unchanged.

Results go to benchmark_results/method_grid_20261111/calibration/.

--v2 analyses the v2 protocol instead (run_v2_matrix.py): YOLOXx-r detections on
the v2 val split, the v2 methods with their frozen detection thresholds, reference
v2_hybrid_q7_s42, results in benchmark_results/v2_val/calibration/.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import chi2, wilcoxon

from run_benchmark_matrix import DATASETS, DETECTORS, METHODS, RESULTS_ROOT, ROOT


CALIBRATION_METHODS = {
    "method_3_fixed_kf_ocsort_r": "Fixed KF (OC-SORT Q, R)",
    "method_3_fixed_kf_calibrated": "Fixed KF (Q, R fitted per dataset)",
    "method_3_fixed_kf_calibrated_pooled": "Fixed KF (one Q, R fitted on all datasets)",
    "method_3_fixed_q_confidence_r": "Fixed Q + confidence R",
    "method_3_base_ocsort_r": "Learned (thesis base, Q4)",
    "method_3_paper_thesis_proxy_ocsort_r": "Learned proxy (Q4)",
    "method_3_paper_innovation_q7_ocsort_r": "Learned innovation, no labels (Q7)",
    "method_3_paper_hybrid_q7_ocsort_r": "Learned hybrid (Q7)",
    "method_3_paper_innovation_q7_ctx_robust_ocsort_r": "Learned innovation + context, robust (Q7)",
}
DATASETS_DIR = Path("C:/Projects/.Datasets")
OUT_DIR = RESULTS_ROOT / "calibration"
MEASUREMENT_DIM = 4
ECE_LEVELS = np.linspace(0.1, 0.9, 9)
MIN_IOU = 0.5
REFERENCE_METHOD = "method_3_paper_hybrid_q7_ocsort_r"
TRANSFER_CALIBRATION_METHODS = (
    "method_3_fixed_kf_ocsort_r",
    "method_3_fixed_kf_calibrated",
    "method_3_fixed_kf_calibrated_pooled",
    "method_3_paper_hybrid_q7_ocsort_r",
)
MIN_SEQUENCE_UPDATES = 50
EXTRA_TRACK_ARGS: list[str] = []   # set by --v2
V2 = False
PAIRED_METRICS = ("nll", "ece", "cov95_error")   # all lower is better
BOOTSTRAP_SAMPLES = 10000
METRIC_FIELDS = [
    "method", "dataset", "updates", "correct_share", "common_updates", "ece",
    "cov68", "cov95", "median_nis", "nll",
    "cov95_x", "cov95_y", "cov95_s", "cov95_r",
    "reacq_updates", "cov95_reacq", "fixed_r_share", "sharp_pos", "sharp_area",
]


def tracker_name(method: str, dataset: str, detector: str = DETECTORS[0]) -> str:
    suffix = "" if detector == DETECTORS[0] else f"_{detector.lower()}"
    return f"calib_{method}_{dataset.lower()}{suffix}"


def out_dir(detector: str) -> Path:
    if V2:
        return OUT_DIR
    return OUT_DIR if detector == DETECTORS[0] else OUT_DIR / detector.lower()


def sequences(dataset: str, split: str) -> list[str]:
    return sorted(seq.name for seq in (DATASETS_DIR / dataset / split).iterdir() if seq.is_dir())


def innovation_path(method: str, dataset: str, seq: str, detector: str = DETECTORS[0]) -> Path:
    return ROOT / "outputs" / tracker_name(method, dataset, detector) / "innovations" / f"{seq}.npz"


def track(method: str, dataset: str, split: str, detector: str = DETECTORS[0]) -> None:
    name = tracker_name(method, dataset, detector)
    if all(innovation_path(method, dataset, seq, detector).exists() for seq in sequences(dataset, split)):
        print(f"skipping {name}: records complete", flush=True)
        return
    command = [
        sys.executable, "run_tracker.py",
        "--dataset", dataset, "--split", split,
        "--detector_name", detector,
        "--tracker_name", name,
        *EXTRA_TRACK_ARGS,
        *METHODS[method],
        "--record_innovations",
    ]
    print(f"\ntracking {name}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def load_ground_truth(dataset: str, split: str, seq: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """frame -> (GT ids, GT boxes as tlbr), keeping evaluated pedestrians only."""
    gt = np.loadtxt(DATASETS_DIR / dataset / split / seq / "gt" / "gt.txt", delimiter=",", ndmin=2)
    keep = gt[:, 6] != 0
    if dataset in ("MOT17", "MOT20"):
        keep &= gt[:, 7] == 1
    gt = gt[keep]
    boxes = gt[:, 2:6].copy()
    boxes[:, 2:] += boxes[:, :2]
    by_frame = {}
    for frame in np.unique(gt[:, 0]).astype(int):
        rows = gt[:, 0] == frame
        by_frame[frame] = (gt[rows, 1].astype(int), boxes[rows])
    return by_frame


def iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    top_left = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    intersection = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area_a = np.prod(boxes_a[:, 2:] - boxes_a[:, :2], axis=1)
    area_b = np.prod(boxes_b[:, 2:] - boxes_b[:, :2], axis=1)
    return intersection / (area_a[:, None] + area_b[None, :] - intersection + 1e-9)


def correct_updates(records: dict[str, np.ndarray], gt: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (mask of correctly associated updates, GT id per update)."""
    count = len(records["frame"])
    gt_ids = np.full(count, -1, dtype=int)
    frames = records["frame"].astype(int)
    for frame in np.unique(frames):
        if frame not in gt:
            continue
        rows = np.flatnonzero(frames == frame)
        frame_ids, frame_boxes = gt[frame]
        overlaps = iou(records["detection_tlbr"][rows], frame_boxes)
        best = overlaps.argmax(axis=1)
        matched = overlaps[np.arange(len(rows)), best] >= MIN_IOU
        gt_ids[rows[matched]] = frame_ids[best[matched]]

    track_ids = records["track_id"].astype(int)
    majority = {}
    for track_id in np.unique(track_ids):
        ids = gt_ids[(track_ids == track_id) & (gt_ids >= 0)]
        if len(ids):
            majority[track_id] = Counter(ids.tolist()).most_common(1)[0][0]
    correct = np.array([
        gt_id >= 0 and majority.get(track_id) == gt_id
        for track_id, gt_id in zip(track_ids, gt_ids)
    ], dtype=bool)
    return correct, gt_ids


def load_updates(method: str, dataset: str, split: str,
                 detector: str = DETECTORS[0]) -> tuple[dict[str, np.ndarray], int]:
    """Correctly associated updates of all sequences plus the total update count."""
    parts, total = [], 0
    for seq in sequences(dataset, split):
        path = innovation_path(method, dataset, seq, detector)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run with --track first")
        with np.load(path) as data:
            records = {key: data[key] for key in data.files}
        total += len(records["frame"])
        if not len(records["frame"]):
            continue
        correct, gt_ids = correct_updates(records, load_ground_truth(dataset, split, seq))
        part = {key: value[correct] for key, value in records.items()}
        part["key"] = np.array([f"{seq}/{int(f)}/{g}" for f, g in zip(part["frame"], gt_ids[correct])])
        part["sequence"] = np.full(len(part["key"]), seq)
        parts.append(part)
    if not parts:
        return {}, total
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}, total


def calibration_metrics(updates: dict[str, np.ndarray]) -> dict[str, float]:
    nis = updates["nis"]
    valid = np.isfinite(nis)
    nis = nis[valid]
    coverage = [(nis <= chi2.ppf(level, MEASUREMENT_DIM)).mean() for level in ECE_LEVELS]
    logdet = updates["logdet_s"][valid]
    finite = np.isfinite(logdet)
    nll = 0.5 * (nis[finite] + logdet[finite] + MEASUREMENT_DIM * np.log(2 * np.pi))
    standardized = updates["innovation"][valid] ** 2 / updates["innovation_variance"][valid]
    per_dim_limit = chi2.ppf(0.95, 1)
    reacquired = updates["gap"][valid] >= 2
    # Sharpness: predicted innovation std relative to object size (smaller = tighter;
    # only meaningful together with coverage).
    variance = updates["innovation_variance"][valid]
    tlbr = updates["detection_tlbr"][valid]
    area = np.prod(tlbr[:, 2:] - tlbr[:, :2], axis=1)
    sharp_pos = np.sqrt(variance[:, 0] + variance[:, 1]) / updates["box_diagonal"][valid]
    sharp_area = np.sqrt(variance[:, 2]) / np.maximum(area, 1.0)
    return {
        "ece": float(np.mean(np.abs(np.array(coverage) - ECE_LEVELS))),
        "cov68": float((nis <= chi2.ppf(0.6827, MEASUREMENT_DIM)).mean()),
        "cov95": float((nis <= chi2.ppf(0.95, MEASUREMENT_DIM)).mean()),
        "median_nis": float(np.median(nis)),
        "nll": float(np.median(nll)),
        **{f"cov95_{axis}": float((standardized[:, i] <= per_dim_limit).mean()) for i, axis in enumerate("xysr")},
        "reacq_updates": int(reacquired.sum()),
        "cov95_reacq": float((nis[reacquired] <= chi2.ppf(0.95, MEASUREMENT_DIM)).mean())
        if reacquired.any() else float("nan"),
        "fixed_r_share": float((updates["r_source"][valid] == 0).mean()),
        "sharp_pos": float(np.nanmedian(sharp_pos)),
        "sharp_area": float(np.nanmedian(sharp_area)),
    }


def analyse(dataset: str, split: str, methods: list[str],
            detector: str = DETECTORS[0]) -> tuple[list[dict], dict[str, dict[str, dict[str, float]]]]:
    """Per-method rows on the common updates, and per-sequence paired statistics
    (method -> sequence -> metric)."""
    loaded = {method: load_updates(method, dataset, split, detector) for method in methods}
    common = set.intersection(*(set(updates["key"]) for updates, _ in loaded.values() if updates))
    common_array = np.array(sorted(common))
    rows, per_sequence = [], {}
    for method, (updates, total) in loaded.items():
        if not updates:
            continue
        in_common = np.isin(updates["key"], common_array)
        shared = {key: value[in_common] for key, value in updates.items()}
        rows.append({
            "method": method,
            "dataset": dataset,
            "updates": total,
            "correct_share": len(updates["key"]) / total,
            "common_updates": int(in_common.sum()),
            **calibration_metrics(shared),
        })
        per_sequence[method] = {}
        for seq in np.unique(shared["sequence"]):
            rows_of_seq = shared["sequence"] == seq
            if rows_of_seq.sum() < MIN_SEQUENCE_UPDATES:
                continue
            metrics = calibration_metrics({key: value[rows_of_seq] for key, value in shared.items()})
            per_sequence[method][str(seq)] = {
                "nll": metrics["nll"], "ece": metrics["ece"], "cov95_error": abs(metrics["cov95"] - 0.95)}
    return rows, per_sequence


def paired_comparison(differences: np.ndarray, rng: np.random.Generator) -> dict:
    resampled = rng.choice(differences, size=(BOOTSTRAP_SAMPLES, len(differences))).mean(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    p_value = (float(wilcoxon(differences).pvalue)
               if len(differences) >= 6 and np.any(differences != 0) else None)
    return {"n": len(differences), "mean_diff": float(differences.mean()),
            "ci_low": float(low), "ci_high": float(high),
            "wins": int((differences < 0).sum()), "p_value": p_value}


def paired_tests(per_sequence_by_dataset: dict[str, dict], methods: list[str], seed: int = 0) -> list[dict]:
    """REFERENCE_METHOD minus each other method, per dataset and pooled ("All").
    Negative = the reference is better (every paired metric is lower-is-better);
    wins = sequences where the reference is better."""
    rng = np.random.default_rng(seed)
    rows = []
    for other in methods:
        if other == REFERENCE_METHOD:
            continue
        for metric in PAIRED_METRICS:
            pooled = []
            for dataset, per_sequence in per_sequence_by_dataset.items():
                reference, baseline = per_sequence.get(REFERENCE_METHOD, {}), per_sequence.get(other, {})
                common = sorted(set(reference) & set(baseline))
                if not common:
                    continue
                differences = np.array([reference[s][metric] - baseline[s][metric] for s in common])
                pooled.append(differences)
                rows.append({"baseline": other, "metric": metric, "dataset": dataset,
                             **paired_comparison(differences, rng)})
            if pooled:
                rows.append({"baseline": other, "metric": metric, "dataset": "All",
                             **paired_comparison(np.concatenate(pooled), rng)})
    return rows


def fmt(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return str(value)
    return f"{value:.3f}"


def write_paired(rows: list[dict], directory: Path) -> None:
    if not rows:
        return
    with (directory / "calibration_paired.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reference_name = CALIBRATION_METHODS.get(REFERENCE_METHOD, REFERENCE_METHOD)
    datasets = list(dict.fromkeys(row["dataset"] for row in rows))
    lines = [f"# Paired per-sequence calibration: {reference_name} minus baseline", "",
             "Mean difference [95% bootstrap CI], sequences where the learned model is better / n, "
             "Wilcoxon p (* < 0.05).  Negative = learned model better (all metrics lower is better).", ""]
    for metric in PAIRED_METRICS:
        lines += [f"## {metric}", "", "| Baseline | " + " | ".join(datasets) + " |",
                  "|---|" + "---|" * len(datasets)]
        for baseline in dict.fromkeys(row["baseline"] for row in rows):
            cells = {row["dataset"]: row for row in rows if row["baseline"] == baseline and row["metric"] == metric}
            texts = []
            for dataset in datasets:
                row = cells.get(dataset)
                if row is None:
                    texts.append("-")
                    continue
                p = row["p_value"]
                p_text = "" if p is None else f", p={p:.3f}{'*' if p < 0.05 else ''}"
                texts.append(f"{row['mean_diff']:+.3g} [{row['ci_low']:+.3g}, {row['ci_high']:+.3g}] "
                             f"{row['wins']}/{row['n']}{p_text}")
            lines.append(f"| {CALIBRATION_METHODS.get(baseline, baseline)} | " + " | ".join(texts) + " |")
        lines.append("")
    (directory / "calibration_paired.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def write_outputs(rows: list[dict], directory: Path = OUT_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "calibration.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    shown = ["ece", "cov68", "cov95", "median_nis", "nll",
             "cov95_x", "cov95_y", "cov95_s", "cov95_r", "cov95_reacq",
             "sharp_pos", "sharp_area", "fixed_r_share"]
    ideal = {"ece": "0", "cov68": "0.683", "median_nis": "3.357", "nll": "lower", "fixed_r_share": "-",
             "sharp_pos": "lower if calibrated", "sharp_area": "lower if calibrated",
             **{m: "0.950" for m in ("cov95", "cov95_x", "cov95_y", "cov95_s", "cov95_r", "cov95_reacq")}}
    lines = ["# Innovation calibration (correctly associated updates common to all methods)", ""]
    for dataset in dict.fromkeys(row["dataset"] for row in rows):
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        lines += [f"## {dataset} ({dataset_rows[0]['common_updates']} common updates)", "",
                  "| Noise model | " + " | ".join(shown) + " |",
                  "|" + "---|" * (len(shown) + 1),
                  "| *ideal* | " + " | ".join(ideal[m] for m in shown) + " |"]
        for row in dataset_rows:
            lines.append(f"| {CALIBRATION_METHODS.get(row['method'], row['method'])} | "
                         + " | ".join(fmt(row[m]) for m in shown) + " |")
        lines.append("")
    (directory / "calibration.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Calibration written to {directory}")


def use_v2() -> None:
    """Switch the module globals to the v2 protocol of run_v2_matrix.py."""
    global V2, DATASETS_DIR, OUT_DIR, METHODS, CALIBRATION_METHODS, REFERENCE_METHOD, EXTRA_TRACK_ARGS
    import run_v2_matrix as v2
    V2 = True
    DATASETS_DIR = v2.DATASETS_DIR
    OUT_DIR = v2.RESULTS_ROOT / "calibration"
    METHODS = dict(v2.MAIN_METHODS)
    CALIBRATION_METHODS = {
        "v2_ocsort": "Fixed KF (OC-SORT Q, R)",
        "v2_fitted": "Fixed KF (Q, R fitted per dataset)",
        "v2_fitted_pooled": "Fixed KF (one Q, R fitted on all datasets)",
        "v2_thesis_proxy_s42": "Learned proxy (Q4)",
        "v2_innovation_q7_s42": "Learned innovation, no labels (Q7)",
        "v2_hybrid_q7_s42": "Learned hybrid (Q7, seed 42)",
        "v2_hybrid_q7_s1": "Learned hybrid (Q7, seed 1)",
        "v2_hybrid_q7_s2": "Learned hybrid (Q7, seed 2)",
    }
    REFERENCE_METHOD = "v2_hybrid_q7_s42"
    EXTRA_TRACK_ARGS = ["--detections_dir", str(v2.DETECTIONS_DIR), "--datasets_dir", str(v2.DATASETS_DIR)]


def main(args: argparse.Namespace) -> None:
    if args.v2:
        use_v2()
        args.detector = "YOLOXx-r"
    if args.methods and set(args.methods) - set(METHODS):
        raise SystemExit(f"unknown methods: {sorted(set(args.methods) - set(METHODS))}")
    methods = args.methods or list(
        CALIBRATION_METHODS if V2 or args.detector == DETECTORS[0] else TRANSFER_CALIBRATION_METHODS)
    if args.track:
        for dataset in args.datasets:
            for method in methods:
                if V2:
                    import run_v2_matrix as v2
                    METHODS[method] = v2.with_thresholds(v2.MAIN_METHODS[method], dataset)
                track(method, dataset, args.split, args.detector)
    rows, per_sequence_by_dataset = [], {}
    for dataset in args.datasets:
        dataset_rows, per_sequence_by_dataset[dataset] = analyse(dataset, args.split, methods, args.detector)
        rows += dataset_rows
    directory = out_dir(args.detector)
    write_outputs(rows, directory)
    if REFERENCE_METHOD in methods:
        write_paired(paired_tests(per_sequence_by_dataset, methods), directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--track", action="store_true",
                        help="first run the tracker with --record_innovations where records are missing")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--methods", nargs="+", default=None,
                        help="default: all CALIBRATION_METHODS for the training detector, "
                             "TRANSFER_CALIBRATION_METHODS for any other detector")
    parser.add_argument("--split", default="val")
    parser.add_argument("--detector", default=DETECTORS[0],
                        help="detections to use, e.g. YOLO11x or YOLOXs (default: %(default)s)")
    parser.add_argument("--v2", action="store_true", help="v2 protocol (see run_v2_matrix.py)")
    main(parser.parse_args())
