"""Run Method 3 with the base and the paper adaptive-Q/R checkpoints over all datasets,
each with the learned noise as is and with R scaled by R_SCALE, plus fixed-noise
Kalman baselines and a Q/R source ablation that share the same association.
make_paper_tables.py turns the resulting summary into the paper tables.

Every method shares the Method 3 tracker flags and differs only in the motion
checkpoint; the motion engine rebuilds each architecture (Q dim, feature dim,
history length, gap normalization) from the checkpoint itself.

Metrics, commands, logs, and per-sequence CSVs are kept under
benchmark_results/method_grid_20261111.  Each tracker output name starts with
the requested method prefix, so it remains identifiable under outputs/ too.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = ROOT / "benchmark_results" / "method_grid_20261111"
DATASETS = ("MOT17", "MOT20", "DanceTrack", "SportsMOT")
DETECTORS = ("YOLOXx-ft",)
# DETECTORS = ("YOLOXx", "YOLO11x", "YOLO26x")

MOTION_CHECKPOINTS = "../motion-predictor/checkpoints"
METHOD_3_ARGS = [
    "--legacy_post_assignment_iou_gate",
    "--use_mahalanobis_cost",
    "--mahalanobis_cost_coefficient", "0.1",
    "--use_learned_association",
    "--association_weights_path", "checkpoints/association_multidataset_v2/best_model.pth",
    "--association_cost_weight", "1.0",
    "--suppress_duplicate_track_births",
    "--cleanup_duplicate_tracks",
    "--prioritize_mature_tracks",
]
# Checkpoint folder -> what it was trained with (read from its saved args).
# All are transformers with d_model 32, 3 layers, dim_ff 64, 2-layer Q/R heads.
PAPER_CHECKPOINTS = {
    "paper_thesis_proxy": "proxy objective, Q dim 4, 15-D features",
    "paper_innovation_q7": "innovation objective, Q dim 7, 15-D features",
    "paper_hybrid_q7": "hybrid objective, Q dim 7, 15-D features",
    "paper_innovation_q7_ctx_robust": "innovation objective (Student-t, gate 18.47), Q dim 7, 18-D detection-context features",
}

METHODS = {
    # "method_1": [
    #     "--weights_path", "motion_model_weights/transformer-encoder-d256-ff512-6l-ft.pth",
    #     "--model_type", "transformer",
    #     "--use_oru",
    #     "--legacy_post_assignment_iou_gate",
    #     "--reupdate_type", "relative",
    # ],
    # "method_2": [
    #     "--no_motion",
    #     "--use_confidence_r",
    #     "--reupdate_type", "none",
    #     "--use_byte",
    #     "--use_oru",
    #     "--legacy_post_assignment_iou_gate",
    # ],
    # d_model 64, 1 layer, dim_ff 128, 1-layer Q/R heads, Q dim 4, 15-D features.
    "method_3_base": [
        *METHOD_3_ARGS,
        "--weights_path", f"{MOTION_CHECKPOINTS}/kf_adaptive_kalman_real_low_data_lightvv_1l_transformer_newarch_kftrackoff/best_model.pth",
    ],
    **{
        f"method_3_{name}": [*METHOD_3_ARGS, "--weights_path", f"{MOTION_CHECKPOINTS}/{name}/best_model.pth"]
        for name in PAPER_CHECKPOINTS
    },
}
# Q/R sweeps on DanceTrack and MOT17 (hybrid_q7) peaked at R/Q = 10 on both, so
# every method is also run with the learned R scaled by 10 (Q unchanged).
R_SCALE = "10"
METHODS.update({
    f"{method}_r{R_SCALE}": [*method_args, "--r_scale", R_SCALE]
    for method, method_args in list(METHODS.items())
})
# Fixed-noise baselines: same Method 3 association, but the network's Q/R are
# ignored (with kalman_fusion_blend 0 the checkpoint then has no effect).
# fixed_q_confidence_r matches the "fixedq-confr" control of run_qr_scale_sweep.py.
FIXED_NOISE_WEIGHTS = f"{MOTION_CHECKPOINTS}/paper_hybrid_q7/best_model.pth"
METHODS.update({
    "method_3_fixed_kf": [
        *METHOD_3_ARGS, "--weights_path", FIXED_NOISE_WEIGHTS,
        "--no_use_learned_q", "--no_use_learned_r",
    ],
    "method_3_fixed_q_confidence_r": [
        *METHOD_3_ARGS, "--weights_path", FIXED_NOISE_WEIGHTS,
        "--no_use_learned_q", "--use_confidence_r",
    ],
})
# Q/R source ablation of the main model (hybrid_q7).  Together with fixed_kf,
# fixed_q_confidence_r and method_3_paper_hybrid_q7 this fills the grid
# Q in {fixed, learned} x R in {fixed, confidence, learned}.
ABLATION_WEIGHTS = f"{MOTION_CHECKPOINTS}/paper_hybrid_q7/best_model.pth"
METHODS.update({
    "method_3_ablation_learned_q_fixed_r": [
        *METHOD_3_ARGS, "--weights_path", ABLATION_WEIGHTS, "--no_use_learned_r",
    ],
    "method_3_ablation_fixed_q_learned_r": [
        *METHOD_3_ARGS, "--weights_path", ABLATION_WEIGHTS, "--no_use_learned_q",
    ],
    "method_3_ablation_learned_q_confidence_r": [
        *METHOD_3_ARGS, "--weights_path", ABLATION_WEIGHTS, "--use_confidence_r",
    ],
})
# The default fixed R ("sort") is the classic SORT matrix: it ignores the measured
# box area and is not positive semidefinite, which breaks learned Q + fixed R.
# These rows use the original OC-SORT R = diag([1,1,10,10]) instead.
METHODS.update({
    "method_3_fixed_kf_ocsort_r": [
        *METHOD_3_ARGS, "--weights_path", FIXED_NOISE_WEIGHTS,
        "--no_use_learned_q", "--no_use_learned_r", "--fixed_r", "ocsort",
    ],
    "method_3_ablation_learned_q_ocsort_r": [
        *METHOD_3_ARGS, "--weights_path", ABLATION_WEIGHTS,
        "--no_use_learned_r", "--fixed_r", "ocsort",
    ],
    "method_3_ablation_fixed_q_learned_r_ocsort_r": [
        *METHOD_3_ARGS, "--weights_path", ABLATION_WEIGHTS,
        "--no_use_learned_q", "--fixed_r", "ocsort",
    ],
})
# Every learned model again with a valid fixed R.  Learned Q and R stay in the
# filter; the fixed R only reaches the Mahalanobis cost and updates that have no
# learned R yet.  These rows are the paper's main table.
LEARNED_METHODS = ["method_3_base", *(f"method_3_{name}" for name in PAPER_CHECKPOINTS)]
METHODS.update({
    f"{method}_ocsort_r": [*METHODS[method], "--fixed_r", "ocsort"]
    for method in LEARNED_METHODS
})

# Calibrated constant-noise baseline: diagonal Q and R fitted per dataset by
# maximum innovation likelihood on the train split (fit_constant_noise.py).
CALIBRATED_NOISE_PATH = f"configs/calibrated_noise_{DETECTORS[0].lower()}.json"
METHODS.update({
    "method_3_fixed_kf_calibrated": [
        *METHOD_3_ARGS, "--weights_path", FIXED_NOISE_WEIGHTS,
        "--no_use_learned_q", "--no_use_learned_r",
        "--calibrated_noise_path", CALIBRATED_NOISE_PATH,
    ],
    # One Q/R fitted to all four train splits at once (equal dataset weight),
    # like the single learned checkpoint trained on all four.
    "method_3_fixed_kf_calibrated_pooled": [
        *METHOD_3_ARGS, "--weights_path", FIXED_NOISE_WEIGHTS,
        "--no_use_learned_q", "--no_use_learned_r",
        "--calibrated_noise_path", CALIBRATED_NOISE_PATH.replace("calibrated_noise_", "calibrated_noise_pooled_"),
    ],
})

# Consumers of the predicted uncertainty: does calibrated, adaptive noise pay off
# once the tracker uses it?  Run on DanceTrack and SportsMOT only, for the learned
# hybrid and the pooled fitted constant.
#   unc<t>:    delete a lost track once its predicted position std exceeds t box
#              diagonals (replaces max_age 30; hard cap uncertainty_max_age 90).
#              For a constant Q this is a fixed, box-size-dependent age limit.
#   boxexp<k>_lost: enlarge the predicted box of a lost track (missed >= 1
#              frame, >= 2 observations) by k position std per side, capped at
#              0.5 box width/height, before IoU.  (The earlier uncapped variant
#              enlarged fresh tracks by ~100 px and collapsed; it was dropped.)
#   lrassoc:   learned per-candidate R in the Mahalanobis cost (learned only; a
#              constant R has no per-candidate R), _logdet adds row-relative
#              log|S| (likelihood ranking; a no-op for any constant R).
CONSUMER_DATASETS = ("DanceTrack", "SportsMOT")
CONSUMER_BASES = ("method_3_paper_hybrid_q7_ocsort_r", "method_3_fixed_kf_calibrated_pooled")
UNCERTAINTY_THRESHOLDS = ("0.25", "0.5", "1.0", "2.0")
BOX_EXPANSION_SIGMAS = ("1", "2")
CONSUMER_METHODS = {}
for base in CONSUMER_BASES:
    for threshold in UNCERTAINTY_THRESHOLDS:
        CONSUMER_METHODS[f"{base}_unc{round(float(threshold) * 100):03d}"] = [
            *METHODS[base], "--max_position_uncertainty", threshold]
    for sigma in BOX_EXPANSION_SIGMAS:
        CONSUMER_METHODS[f"{base}_boxexp{sigma}_lost"] = [
            *METHODS[base], "--association_box_expansion_sigma", sigma]
# Control for boxexp1_lost: the same lost-track gating, but a FIXED per-side buffer
# (fraction of box size, no uncertainty).  0.25 ~ the median uncertainty-driven
# expansion on DanceTrack (0.23 box widths), 0.5 = the cap.  Run on the hybrid,
# whose DanceTrack gain it has to explain away.
BOX_FIXED_FRACTIONS = ("0.25", "0.5")
for fraction in BOX_FIXED_FRACTIONS:
    CONSUMER_METHODS[f"method_3_paper_hybrid_q7_ocsort_r_boxfix{round(float(fraction) * 100):03d}_lost"] = [
        *METHODS["method_3_paper_hybrid_q7_ocsort_r"], "--association_box_expansion_fixed", fraction]
CONSUMER_METHODS["method_3_paper_hybrid_q7_ocsort_r_lrassoc"] = [
    *METHODS["method_3_paper_hybrid_q7_ocsort_r"], "--learned_r_in_association"]
CONSUMER_METHODS["method_3_paper_hybrid_q7_ocsort_r_lrassoc_logdet"] = [
    *METHODS["method_3_paper_hybrid_q7_ocsort_r"], "--learned_r_in_association",
    "--mahalanobis_include_logdet"]
METHODS.update(CONSUMER_METHODS)
METHOD_DATASETS = {method: CONSUMER_DATASETS for method in CONSUMER_METHODS}

# Detector transfer: the paper's four main configurations again with detectors that
# no noise model (learned or fitted constant) saw in training.  Both the learned
# checkpoint and the pooled constant (fitted on YOLOXx-ft) are used unchanged; every
# method keeps the same default detection thresholds.  YOLOXx-r is not held out (it
# was in the learned models' training data), so it is not used here.
TRANSFER_DETECTORS = ("YOLO11x", "YOLOXs")
TRANSFER_METHODS = (
    "method_3_fixed_kf_ocsort_r",
    "method_3_fixed_kf_calibrated_pooled",
    "method_3_paper_hybrid_q7_ocsort_r",
    "method_3_paper_hybrid_q7_ocsort_r_boxexp1_lost",   # DanceTrack/SportsMOT, as on val
)
METHOD_DETECTORS = {method: (*DETECTORS, *TRANSFER_DETECTORS) for method in TRANSFER_METHODS}

# Association-scorer ablation: the learned association scorer (METHOD_3_ARGS) takes the
# KF position/scale std as two of its 14 inputs and was trained on candidates exported
# with an earlier learned motion model, so it could favour one noise model's
# uncertainties.  "_noassoc" drops the scorer (plain OC-SORT association cost) and
# keeps everything else, to check that the noise-model ranking does not depend on it.
SCORER_FLAGS = {"--use_learned_association": 0, "--association_weights_path": 1,
                "--association_cost_weight": 1}   # flag -> number of values it takes


def without_scorer(args: list[str]) -> list[str]:
    out, skip = [], 0
    for arg in args:
        if skip:
            skip -= 1
        elif arg in SCORER_FLAGS:
            skip = SCORER_FLAGS[arg]
        else:
            out.append(arg)
    return out


NOASSOC_METHODS = {f"{method}_noassoc": without_scorer(METHODS[method]) for method in TRANSFER_METHODS}
METHODS.update(NOASSOC_METHODS)
METHOD_DATASETS.update({f"{method}_noassoc": METHOD_DATASETS[method]
                        for method in TRANSFER_METHODS if method in METHOD_DATASETS})
# The scorer turned out to penalise the learned noise model (val), so the transfer
# detectors are also run without it.
METHOD_DETECTORS.update({f"{method}_noassoc": METHOD_DETECTORS[method] for method in TRANSFER_METHODS})
# The paper's pipeline is the scorer-free one, so its consumer table needs the
# consumers and their controls without the scorer too (DanceTrack/SportsMOT).
NOASSOC_CONSUMERS = (
    "method_3_fixed_kf_calibrated_pooled_boxexp1_lost",
    "method_3_paper_hybrid_q7_ocsort_r_boxfix025_lost",
    "method_3_paper_hybrid_q7_ocsort_r_boxfix050_lost",
    "method_3_paper_hybrid_q7_ocsort_r_unc050",
    "method_3_fixed_kf_calibrated_pooled_unc050",
)
METHODS.update({f"{method}_noassoc": without_scorer(METHODS[method]) for method in NOASSOC_CONSUMERS})
METHOD_DATASETS.update({f"{method}_noassoc": CONSUMER_DATASETS for method in NOASSOC_CONSUMERS})

SUMMARY_FIELDS = [
    "method", "dataset", "split", "detector", "tracker_name", "exit_code",
    "aggregate_fps", "tracking_time_seconds", "total_frames",
    "HOTA", "ASSA", "DETA", "IDF1", "MOTA", "MOTP", "IDSW",
    "TP", "FP", "FN", "MT", "ML",
]

FPS_LINE = re.compile(
    r"^\[(?P<sequence>[^\]]+)\] completed in (?P<seconds>[0-9.]+)s \((?P<fps>[0-9.]+) FPS\)$"
)


def parse_metrics(path: Path) -> dict[str, float | int]:
    metrics: dict[str, float | int] = {}
    if not path.exists():
        return metrics
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        try:
            number = float(value)
        except ValueError:
            continue
        metrics[key] = int(number) if number.is_integer() else number
    return metrics


def parse_tracking_performance(log_path: Path, dataset: str) -> dict:
    """Read tracker-reported sequence timings and calculate an overall FPS."""
    per_sequence = []
    if not log_path.exists():
        return {"per_sequence": per_sequence}
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = FPS_LINE.match(line)
        if not match:
            continue
        item = {
            "sequence": match["sequence"],
            "tracking_time_seconds": float(match["seconds"]),
            "fps": float(match["fps"]),
        }
        seqinfo = Path("C:/Projects/.Datasets") / dataset / "val" / item["sequence"] / "seqinfo.ini"
        if seqinfo.exists():
            length_match = re.search(r"^seqLength=(\d+)$", seqinfo.read_text(encoding="utf-8"), re.MULTILINE)
            if length_match:
                item["frames"] = int(length_match.group(1))
        per_sequence.append(item)
    result = {"per_sequence": per_sequence}
    if per_sequence:
        result["tracking_time_seconds"] = round(sum(item["tracking_time_seconds"] for item in per_sequence), 6)
        total_frames = sum(item.get("frames", 0) for item in per_sequence)
        if total_frames:
            result["total_frames"] = total_frames
            result["aggregate_fps"] = round(total_frames / result["tracking_time_seconds"], 6)
    return result


def write_summary_files(runs: list[dict]) -> None:
    """Persist the summary in both machine-readable and thesis-table formats."""
    (RESULTS_ROOT / "benchmark_summary.json").write_text(
        json.dumps({"runs": runs}, indent=2) + "\n", encoding="utf-8"
    )
    with (RESULTS_ROOT / "benchmark_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for run in runs:
            flattened = {**run, **run.get("performance", {}), **run.get("metrics", {})}
            writer.writerow({field: flattened.get(field, "") for field in SUMMARY_FIELDS})


def backfill_existing_records() -> list[dict]:
    """Add performance data to records written before the FPS schema existed."""
    summary_path = RESULTS_ROOT / "benchmark_summary.json"
    if not summary_path.exists():
        return []
    runs = json.loads(summary_path.read_text(encoding="utf-8")).get("runs", [])
    for run in runs:
        run["performance"] = parse_tracking_performance(
            RESULTS_ROOT / run["log"], run["dataset"]
        )
        run_path = RESULTS_ROOT / run["tracker_name"] / "run.json"
        run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    write_summary_files(runs)
    return runs


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Run the val benchmark matrix (completed runs are skipped).")
    parser.add_argument("--detectors", nargs="*", default=None, metavar="DETECTOR",
                        help="only run these detectors, e.g. --detectors YOLO11x YOLOXs")
    only_detectors = parser.parse_args().detectors
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    runs = backfill_existing_records()
    completed_keys = {
        (run["method"], run["dataset"], run["detector"])
        for run in runs
        if run.get("exit_code") == 0 and run.get("metrics")
    }
    for method, method_args in METHODS.items():
        for dataset in METHOD_DATASETS.get(method, DATASETS):
            for detector in METHOD_DETECTORS.get(method, DETECTORS):
                if only_detectors and detector not in only_detectors:
                    continue
                if (method, dataset, detector) in completed_keys:
                    print(f"skipping completed {method}_{dataset.lower()}_{detector.lower()}", flush=True)
                    continue
                tracker_name = f"{method}_{dataset.lower()}_{detector.lower()}"
                run_dir = RESULTS_ROOT / tracker_name
                run_dir.mkdir(exist_ok=True)
                command = [
                    sys.executable,
                    "run_tracker.py",
                    "--dataset", dataset,
                    "--split", "val",
                    "--detector_name", detector,
                    "--tracker_name", tracker_name,
                    *method_args,
                ]
                evaluation_command = [
                    sys.executable,
                    "-c",
                    (
                        "from evaluate import evaluate; "
                        f"evaluate({dataset!r}, 'val', trackers_to_eval=[{tracker_name!r}], "
                        "datasets_dir='C:/Projects/.Datasets')"
                    ),
                ]
                started_at = datetime.now(timezone.utc).isoformat()
                print(f"\n[{started_at}] starting {tracker_name}", flush=True)
                metric_source = ROOT / "results" / f"{tracker_name}-results.txt"
                csv_source = ROOT / "results" / "per_seq" / f"{tracker_name}.csv"
                expected_outputs = [
                    ROOT / "outputs" / tracker_name / f"{seq.name}.txt"
                    for seq in (Path("C:/Projects/.Datasets") / dataset / "val").iterdir()
                    if seq.is_dir()
                ]
                existing_outputs_complete = bool(expected_outputs) and all(path.exists() for path in expected_outputs)
                with (run_dir / "run.log").open("a", encoding="utf-8") as log:
                    if existing_outputs_complete:
                        log.write("Reusing complete tracker outputs from a prior evaluation-only failure.\n\n")
                        tracking_code = 0
                    else:
                        log.write("Tracking command:\n" + " ".join(command) + "\n\n")
                        tracking_code = subprocess.run(
                            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
                        ).returncode
                    evaluation_code = None
                    if tracking_code == 0:
                        log.write("\nEvaluation command:\n" + " ".join(evaluation_command) + "\n\n")
                        evaluation_code = subprocess.run(
                            evaluation_command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
                        ).returncode
                exit_code = tracking_code if tracking_code != 0 else evaluation_code
                if metric_source.exists():
                    shutil.copy2(metric_source, run_dir / "metrics.txt")
                if csv_source.exists():
                    shutil.copy2(csv_source, run_dir / "per_sequence_metrics.csv")
                run = {
                    "method": method,
                    "dataset": dataset,
                    "split": "val",
                    "detector": detector,
                    "tracker_name": tracker_name,
                    "tracking_command": command,
                    "evaluation_command": evaluation_command,
                    "started_at_utc": started_at,
                    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                    "exit_code": exit_code,
                    "metrics": parse_metrics(metric_source),
                    "performance": parse_tracking_performance(run_dir / "run.log", dataset),
                    "log": str((run_dir / "run.log").relative_to(RESULTS_ROOT)),
                }
                runs = [prior for prior in runs if (prior["method"], prior["dataset"], prior["detector"]) != (method, dataset, detector)]
                runs.append(run)
                (run_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
                write_summary_files(runs)
                print(f"finished {tracker_name}: exit code {exit_code}", flush=True)

    write_summary_files(runs)


if __name__ == "__main__":
    main()
