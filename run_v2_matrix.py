"""v2 validation benchmark (COCO-detector protocol, see prepare_split_v2.py).

All methods use the base COCO YOLOX-X detections (YOLOXx-r) on the v2 validation
split (MOT17/MOT20: second half of every train sequence; DanceTrack/SportsMOT:
official val) and the same tracker as the paper: OC-SORT with a Mahalanobis term
of weight 0.1, duplicate-birth suppression and mature-track priority, no learned
association model.  Methods differ only in the Kalman noise.

Stages (completed runs are skipped, so a stage can be restarted):
  sweep   OC-SORT with its default constant noise, for several detection
          thresholds (high = init-track threshold; low stays 0.1).  The best
          HOTA per dataset is written to thresholds.json and then frozen.
  main    every method with the frozen thresholds.
  mahal   association ablation with the frozen thresholds: OC-SORT, fitted and
          hybrid s42 with Mahalanobis cost weight 0 (term off), 0.3 and 1.0 (main
          uses 0.1), with the 95% chi-square gate, and the hybrid with its learned R
          in the association distance.  The cost term is min(d^2 / 9.49, 1), so a
          badly calibrated covariance saturates it and it stops discriminating.
          With --legacy_post_assignment_iou_gate the Hungarian step sees IoU-invalid
          pairs with zero Mahalanobis cost, so large weights push it onto invalid
          pairs (removed afterwards) and the gate only acts after assignment.
  masked  as mahal, but without the legacy gate (invalid pairs are masked before
          assignment): weight 0.1, 0.3, 1.0 and the chi-square gate, plus the hybrid
          with learned R in the association at weight 0.3.
  motion  DeepSORT-style association without appearance (--motion_association,
          masked): tracks with >= 3 updates are ranked by d^2 / 9.49 alone inside
          the 95% chi-square gate, younger tracks keep the IoU cost.  _motion_gate
          has no IoU requirement for mature tracks, _motion_iou keeps it.
          OC-SORT, fitted and hybrid s42; fitted and hybrid also with 99% and
          99.9% gates (_motion_gate99, _motion_gate999).
  recal   fitted and hybrid s42 with the per-gap association covariance scale of
          fit_association_calibration.py (fitted on the early-stopping split):
          main pipeline (_recal), _motion_gate_recal and _motion_iou_recal.

  python run_v2_matrix.py --stage sweep
  python run_v2_matrix.py --stage main

Results: benchmark_results/v2_val/{summary.csv, summary.json, thresholds.json,
<tracker_name>/run.log, metrics.txt, per_sequence_metrics.csv}.  Every dataset
runs in its own worker (one process at a time per dataset).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLIT_ROOT = Path("C:/Projects/.Splits-v2")
DATASETS_DIR = SPLIT_ROOT / "tracking"
DETECTIONS_DIR = SPLIT_ROOT / "detections"
DETECTOR = "YOLOXx-r"
RESULTS_ROOT = ROOT / "benchmark_results" / "v2_val"
THRESHOLDS_PATH = RESULTS_ROOT / "thresholds.json"
DATASETS = ("MOT17", "MOT20", "DanceTrack", "SportsMOT")
CHECKPOINTS = "../motion-predictor/checkpoints"

# The paper's tracker (METHOD_3_ARGS of run_benchmark_matrix.py without the scorer).
PIPELINE = [
    "--legacy_post_assignment_iou_gate",
    "--use_mahalanobis_cost", "--mahalanobis_cost_coefficient", "0.1",
    "--suppress_duplicate_track_births",
    "--cleanup_duplicate_tracks",
    "--prioritize_mature_tracks",
    "--fixed_r", "ocsort",
]
# With --no_use_learned_q/r and kalman_fusion_blend 0 the checkpoint has no effect;
# it is only loaded because the motion engine needs one.
CONSTANT = [*PIPELINE, "--weights_path", f"{CHECKPOINTS}/v2_hybrid_q7_s42/best_model.pth",
            "--no_use_learned_q", "--no_use_learned_r"]

SWEEP_THRESHOLDS = ("0.2", "0.3", "0.4", "0.5", "0.6", "0.7")
# The first sweep peaked at the grid edge on these datasets, so it was extended there.
SWEEP_EXTRA = {"MOT20": ("0.15",), "SportsMOT": ("0.8", "0.9")}
SWEEP_METHODS = {f"v2_ocsort_h{round(float(t) * 100):02d}": [
    *CONSTANT, "--high_score_det_threshold", t, "--init_track_score_threshold", t]
    for t in sorted({*SWEEP_THRESHOLDS, *(t for ts in SWEEP_EXTRA.values() for t in ts)}, key=float)}


def sweep_methods(dataset: str) -> list[str]:
    grid = {*SWEEP_THRESHOLDS, *SWEEP_EXTRA.get(dataset, ())}
    return [m for m, a in SWEEP_METHODS.items() if a[a.index("--high_score_det_threshold") + 1] in grid]

LEARNED = ("v2_hybrid_q7_s42", "v2_hybrid_q7_s1", "v2_hybrid_q7_s2",
           "v2_innovation_q7_s42", "v2_thesis_proxy_s42")
MAIN_METHODS = {
    "v2_ocsort": CONSTANT,
    "v2_fitted": [*CONSTANT, "--calibrated_noise_path", "configs/calibrated_noise_v2_yoloxx-r.json"],
    "v2_fitted_pooled": [*CONSTANT, "--calibrated_noise_path",
                         "configs/calibrated_noise_pooled_v2_yoloxx-r.json"],
    **{f"{name}": [*PIPELINE, "--weights_path", f"{CHECKPOINTS}/{name}/best_model.pth"]
       for name in LEARNED},
}

def with_mahalanobis(method_args: list[str], coefficient: str) -> list[str]:
    """Copy of method_args with another Mahalanobis cost weight ("0" removes the term)."""
    args = list(method_args)
    i = args.index("--use_mahalanobis_cost")
    if coefficient == "0":
        del args[i:i + 3]
    else:
        args[i + 2] = coefficient
    return args


MAHAL_BASES = ("v2_ocsort", "v2_fitted", "v2_hybrid_q7_s42")
MAHAL_METHODS = {
    **{f"{m}_mc{c.replace('.', '')}": with_mahalanobis(MAIN_METHODS[m], c)
       for m in MAHAL_BASES for c in ("0", "0.3", "1.0")},
    **{f"{m}_gate": [*MAIN_METHODS[m], "--use_mahalanobis_gate"] for m in MAHAL_BASES},
    "v2_hybrid_q7_s42_lra": [*MAIN_METHODS["v2_hybrid_q7_s42"], "--learned_r_in_association"],
    "v2_hybrid_q7_s42_lra_mc10": [*with_mahalanobis(MAIN_METHODS["v2_hybrid_q7_s42"], "1.0"),
                                  "--learned_r_in_association"],
}
def masked(method_args: list[str]) -> list[str]:
    return [a for a in method_args if a != "--legacy_post_assignment_iou_gate"]


MASKED_METHODS = {
    **{f"{m}_masked_mc{c.replace('.', '')}": masked(with_mahalanobis(MAIN_METHODS[m], c))
       for m in MAHAL_BASES for c in ("0.1", "0.3", "1.0")},
    **{f"{m}_masked_gate": masked([*MAIN_METHODS[m], "--use_mahalanobis_gate"]) for m in MAHAL_BASES},
    "v2_hybrid_q7_s42_masked_lra_mc03": masked([*with_mahalanobis(MAIN_METHODS["v2_hybrid_q7_s42"], "0.3"),
                                                 "--learned_r_in_association"]),
}
def motion_driven(method_args: list[str], pure_gate: bool) -> list[str]:
    """Association ranked by the Kalman covariance alone (DeepSORT without appearance).

    Masked assignment, no OC-SORT Mahalanobis term; tracks with >= 3 updates are
    ranked by min(d^2 / 9.49, 1) and may match only inside the 95% chi-square
    gate; younger tracks (initial covariance) keep the OC-SORT IoU cost.
    pure_gate: no IoU requirement for mature tracks; otherwise the IoU threshold
    of the phase still applies.
    """
    args = [*masked(with_mahalanobis(method_args, "0")), "--motion_association"]
    if not pure_gate:
        args.append("--motion_association_require_iou")
    return args


MOTION_METHODS = {
    **{f"{m}_motion_gate": motion_driven(MAIN_METHODS[m], pure_gate=True) for m in MAHAL_BASES},
    **{f"{m}_motion_iou": motion_driven(MAIN_METHODS[m], pure_gate=False) for m in MAHAL_BASES},
    # Wider gates (99%, 99.9% of chi-square(4)): equivalent, for association, to
    # inflating an overconfident covariance until its coverage is right.
    **{f"{m}_motion_gate{name}": [*motion_driven(MAIN_METHODS[m], pure_gate=True),
                                  "--mahalanobis_gate_threshold", threshold]
       for m in ("v2_fitted", "v2_hybrid_q7_s42")
       for name, threshold in (("99", "13.2767"), ("999", "18.4668"))},
}
def recalibrated(method_args: list[str], base: str) -> list[str]:
    return [*method_args, "--association_calibration_path",
            f"configs/association_calibration_v2_{base}.json"]


# The hybrid needs a full 30-frame history before its learned noise applies; until
# then it falls back to the KF's constant noise.  _fb makes that fallback the
# fitted constants (learned noise still wins whenever it is available).
FITTED_NOISE = "configs/calibrated_noise_v2_yoloxx-r.json"
FALLBACK_METHODS = {
    "v2_hybrid_q7_s42_fb": [*MAIN_METHODS["v2_hybrid_q7_s42"], "--calibrated_noise_path", FITTED_NOISE],
}
FALLBACK_METHODS["v2_hybrid_q7_s42_fb_motion_gate"] = motion_driven(FALLBACK_METHODS["v2_hybrid_q7_s42_fb"], pure_gate=True)
FALLBACK_METHODS["v2_hybrid_q7_s42_fb_motion_iou"] = motion_driven(FALLBACK_METHODS["v2_hybrid_q7_s42_fb"], pure_gate=False)
BASE_METHODS = {**MAIN_METHODS, **MOTION_METHODS, **FALLBACK_METHODS}

RECAL_BASES = ("v2_fitted", "v2_hybrid_q7_s42_fb")
RECAL_METHODS = {
    **FALLBACK_METHODS,
    **{f"{m}_recal": recalibrated(BASE_METHODS[m], m) for m in RECAL_BASES},
    **{f"{m}_motion_gate_recal": recalibrated(BASE_METHODS[f"{m}_motion_gate"], m) for m in RECAL_BASES},
    **{f"{m}_motion_iou_recal": recalibrated(BASE_METHODS[f"{m}_motion_iou"], m) for m in RECAL_BASES},
}
STAGE_METHODS = {"sweep": SWEEP_METHODS, "main": MAIN_METHODS, "mahal": MAHAL_METHODS,
                 "masked": MASKED_METHODS, "motion": MOTION_METHODS, "recal": RECAL_METHODS}

SUMMARY_FIELDS = ["stage", "method", "dataset", "detector", "high_threshold", "tracker_name",
                  "exit_code", "seconds", "HOTA", "ASSA", "DETA", "IDF1", "MOTA", "IDSW", "FP", "FN"]
_lock = threading.Lock()


def parse_metrics(path: Path) -> dict:
    metrics = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(":")
            try:
                number = float(value)
            except ValueError:
                continue
            metrics[key.strip()] = int(number) if number.is_integer() else number
    return metrics


def load_runs() -> list[dict]:
    path = RESULTS_ROOT / "summary.json"
    return json.loads(path.read_text(encoding="utf-8"))["runs"] if path.exists() else []


def save_runs(runs: list[dict]) -> None:
    runs = sorted(runs, key=lambda r: (r["stage"], r["method"], DATASETS.index(r["dataset"])))
    (RESULTS_ROOT / "summary.json").write_text(json.dumps({"runs": runs}, indent=1) + "\n", encoding="utf-8")
    with (RESULTS_ROOT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for run in runs:
            writer.writerow({k: {**run, **run["metrics"]}.get(k, "") for k in SUMMARY_FIELDS})


def run_one(stage: str, method: str, method_args: list[str], dataset: str, runs: list[dict]) -> None:
    tracker_name = f"{method}_{dataset.lower()}_{DETECTOR.lower()}"
    run_dir = RESULTS_ROOT / tracker_name
    run_dir.mkdir(parents=True, exist_ok=True)
    common = ["--dataset", dataset, "--split", "val", "--datasets_dir", str(DATASETS_DIR),
              "--detections_dir", str(DETECTIONS_DIR), "--detector_name", DETECTOR,
              "--tracker_name", tracker_name]
    track_cmd = [sys.executable, "run_tracker.py", *common, *method_args]
    eval_cmd = [sys.executable, "-c",
                f"from evaluate import evaluate; evaluate({dataset!r}, 'val', "
                f"trackers_to_eval=[{tracker_name!r}], datasets_dir={str(DATASETS_DIR)!r})"]
    print(f"[{dataset}] start {tracker_name}", flush=True)
    started = time.time()
    with (run_dir / "run.log").open("w", encoding="utf-8") as log:
        log.write("Tracking command:\n" + " ".join(track_cmd) + "\n\n"); log.flush()
        code = subprocess.run(track_cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        if code == 0:
            log.write("\nEvaluation command:\n" + " ".join(eval_cmd) + "\n\n"); log.flush()
            code = subprocess.run(eval_cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    metric_file = ROOT / "results" / f"{tracker_name}-results.txt"
    csv_file = ROOT / "results" / "per_seq" / f"{tracker_name}.csv"
    if code == 0:
        (run_dir / "metrics.txt").write_bytes(metric_file.read_bytes())
        (run_dir / "per_sequence_metrics.csv").write_bytes(csv_file.read_bytes())
    high = method_args[method_args.index("--high_score_det_threshold") + 1] \
        if "--high_score_det_threshold" in method_args else ""
    run = {"stage": stage, "method": method, "dataset": dataset, "detector": DETECTOR,
           "high_threshold": high, "tracker_name": tracker_name, "exit_code": code,
           "seconds": round(time.time() - started, 1), "tracking_command": track_cmd,
           "finished_at_utc": datetime.now(timezone.utc).isoformat(),
           "metrics": parse_metrics(run_dir / "metrics.txt") if code == 0 else {}}
    with _lock:
        runs[:] = [r for r in runs if (r["method"], r["dataset"]) != (method, dataset)] + [run]
        save_runs(runs)
    hota = run["metrics"].get("HOTA")
    print(f"[{dataset}] done  {tracker_name}: exit {code}"
          + (f", HOTA {100 * hota:.2f}" if hota is not None else "") + f" ({run['seconds']:.0f}s)", flush=True)


def with_thresholds(method_args: list[str], dataset: str) -> list[str]:
    high = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))[dataset]["high_threshold"]
    return [*method_args, "--high_score_det_threshold", high, "--init_track_score_threshold", high]


def select_thresholds(runs: list[dict]) -> None:
    chosen = {}
    for dataset in DATASETS:
        sweep = [r for r in runs if r["stage"] == "sweep" and r["dataset"] == dataset and r["metrics"]]
        if len(sweep) < len(sweep_methods(dataset)):
            raise SystemExit(f"sweep incomplete for {dataset}")
        best = max(sweep, key=lambda r: r["metrics"]["HOTA"])
        chosen[dataset] = {"high_threshold": best["high_threshold"], "low_threshold": "0.1",
                           "HOTA": best["metrics"]["HOTA"],
                           "sweep_HOTA": {r["high_threshold"]: round(r["metrics"]["HOTA"], 4)
                                          for r in sorted(sweep, key=lambda r: float(r["high_threshold"]))}}
        print(f"{dataset}: high threshold {best['high_threshold']} (HOTA {100 * best['metrics']['HOTA']:.2f}) | "
              + " ".join(f"{t}:{100 * h:.2f}" for t, h in chosen[dataset]["sweep_HOTA"].items()))
    THRESHOLDS_PATH.write_text(json.dumps(chosen, indent=1) + "\n", encoding="utf-8")
    print(f"written to {THRESHOLDS_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 validation benchmark on YOLOXx-r")
    parser.add_argument("--stage", choices=list(STAGE_METHODS), required=True)
    parser.add_argument("--methods", nargs="*", default=None, help="only these methods")
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("--rerun", action="store_true", help="rerun completed runs too")
    args = parser.parse_args()

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    methods = STAGE_METHODS[args.stage]
    if args.methods:
        unknown = set(args.methods) - set(methods)
        if unknown:
            raise SystemExit(f"unknown methods for stage {args.stage}: {sorted(unknown)}")
        methods = {m: a for m, a in methods.items() if m in args.methods}
    if args.stage != "sweep" and not THRESHOLDS_PATH.exists():
        raise SystemExit(f"{THRESHOLDS_PATH} missing: run --stage sweep first")
    done = {(r["method"], r["dataset"]) for r in runs if r["exit_code"] == 0 and r["metrics"]}

    def worker(dataset: str) -> None:
        for method, method_args in methods.items():
            if args.stage == "sweep" and method not in sweep_methods(dataset):
                continue
            if (method, dataset) in done and not args.rerun:
                print(f"[{dataset}] skip  {method} (done)", flush=True)
                continue
            if args.stage != "sweep":
                method_args = with_thresholds(method_args, dataset)
            run_one(args.stage, method, method_args, dataset, runs)

    threads = [threading.Thread(target=worker, args=(d,)) for d in args.datasets]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if args.stage == "sweep" and not args.methods and set(args.datasets) == set(DATASETS):
        select_thresholds(runs)


if __name__ == "__main__":
    main()
