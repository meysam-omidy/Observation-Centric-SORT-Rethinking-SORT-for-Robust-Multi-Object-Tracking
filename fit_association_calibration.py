"""Fit a per-gap coverage recalibration of the association covariance (v2 protocol).

A noise model can be sharp but overconfident: the true detection of a track then
falls outside the 95% chi-square gate far more often than 5% of the time,
especially after the track was missed for some frames.  This script measures, at
association time, the squared Mahalanobis distance d^2 of the true detection of
every established track (>= 3 real updates, labelled with a ground-truth identity)
and fits, per gap bucket (frames since the track's last update), the scale

    scale = 95th percentile of d^2 / chi2_4(0.95)

so that S -> scale * S gives 95% coverage in that bucket.  The tracker applies it
with --association_calibration_path (ocsort.py, association_gap_scales); the
Kalman filter itself is unchanged.

Data: the noise-model EARLY-STOPPING split of prepare_split_v2.py (MOT17/MOT20:
the frames just before the validation half; DanceTrack/SportsMOT: the held-out
train sequences) with the original YOLOXx-r detections.  It is disjoint from the
validation data, so nothing is tuned on validation.  MOT sequences are tracked
only up to the end of the early-stopping frames.  Each method runs its own main
v2 pipeline (run_v2_matrix.BASE_METHODS) with the frozen thresholds.

  python fit_association_calibration.py                    # fitted + hybrid s42 (fitted fallback)
  python fit_association_calibration.py --summary_only     # refit from saved d^2

Output: configs/association_calibration_v2_<method>.json and
benchmark_results/v2_val/association_calibration/{<method>_<dataset>.npz, summary.md}.
"""
from __future__ import annotations

import argparse
import configparser
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import chi2

import run_v2_matrix as v2

NOISE_SPLIT_DIR = v2.SPLIT_ROOT / "noise-model"
ORIGINAL_DETECTIONS_DIR = Path("C:/Projects/.Detections")
OUT_DIR = v2.RESULTS_ROOT / "association_calibration"
CONFIG_DIR = v2.ROOT / "configs"
DEFAULT_METHODS = ("v2_fitted", "v2_hybrid_q7_s42_fb")
MIN_OBSERVATIONS = 3          # = motion_association_min_observations
MATCH_IOU = 0.5
GATE = float(chi2.ppf(0.95, 4))   # 9.4877
GAP_EDGES = (1, 3, 10, None)   # bucket upper limits on track.age at association
MIN_SAMPLES = 100


def last_stop_frame(dataset: str, seq: str) -> int | None:
    split = json.loads((v2.SPLIT_ROOT / "split_v2.json").read_text(encoding="utf-8"))
    frames = split["datasets"][dataset].get(seq, {}).get("frames", {})
    return frames["stop"][1] if "stop" in frames else None


def collect(method: str, dataset: str) -> dict:
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # 0/0 aspect ratio of degenerate boxes
    import run_tracker
    from analyze_tracking import AssociationAttribution, load_gt, oracle_gt_detection_matches
    from ocsort import OCSORTTracker

    args = run_tracker.parse_args([
        "--dataset", dataset, "--split", "val",
        "--datasets_dir", str(NOISE_SPLIT_DIR), "--detections_dir", str(ORIGINAL_DETECTIONS_DIR),
        "--detector_name", v2.DETECTOR, "--tracker_name", f"assoc_cal_{method}_{dataset.lower()}",
        *v2.with_thresholds(v2.BASE_METHODS[method], dataset),
    ])
    motion_engine = run_tracker.build_shared_motion_engine(args, 1)
    gaps, distances, started = [], [], time.time()
    for seq in run_tracker.collect_seqs(args):
        seq_dir = NOISE_SPLIT_DIR / dataset / "val" / seq
        info = configparser.ConfigParser()
        info.read(seq_dir / "seqinfo.ini")
        section = info["Sequence"]
        config = run_tracker.tracker_config(args, section["imWidth"], section["imHeight"], log_path=None)
        config["collect_association_diagnostics"] = True  # read by AssociationAttribution
        tracker = OCSORTTracker(config, motion_engine=motion_engine, association_engine=None)
        detections = np.atleast_2d(np.loadtxt(run_tracker.detection_file_path(args, seq), delimiter=","))
        gt = load_gt(str(seq_dir), dataset in ("MOT17", "MOT20"))
        attribution = AssociationAttribution(MATCH_IOU)
        state = {"seen": set()}

        def observer(phase, tracks, detections, scores, detection_indices, **_):
            column = {int(k): j for j, k in enumerate(detection_indices)}
            mask = np.zeros((len(tracks), len(detections)), dtype=bool)
            rows = []
            for i, track in enumerate(tracks):
                gt_id = state["track_to_gt"].get(track.id)
                det = state["gt_to_det"].get(gt_id) if gt_id is not None else None
                if (det is None or int(det) not in column or track.observation_count < MIN_OBSERVATIONS
                        or track.id in state["seen"]):
                    continue
                mask[i, column[int(det)]] = True
                rows.append((i, column[int(det)], track))
            if not rows:
                return
            d2 = tracker._mahalanobis_distances(tracks, detections, scores, mask)
            for i, j, track in rows:
                state["seen"].add(track.id)
                gaps.append(int(track.age))
                distances.append(float(d2[i, j]))

        stop = last_stop_frame(dataset, seq)
        frames = int(section["seqLength"]) if stop is None else stop
        for frame in range(1, frames + 1):
            frame_dets = detections[detections[:, 0] == frame][:, 1:] if len(detections) else np.empty((0, 5))
            gt_to_det, _ = oracle_gt_detection_matches(gt.get(frame, []), frame_dets, MATCH_IOU)
            state.update(track_to_gt=dict(attribution.track_to_gt), gt_to_det=gt_to_det, seen=set())
            tracker.update(frame_dets, association_observer=observer)
            attribution.consume_frame(frame, gt.get(frame, []), frame_dets,
                                      tracker.last_association_diagnostics, tracker)
        print(f"[{method}/{dataset}] {seq} done ({len(distances)} samples)", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_DIR / f"{method}_{dataset}.npz", gap=np.array(gaps), d2=np.array(distances))
    return {"method": method, "dataset": dataset, "samples": len(distances),
            "seconds": round(time.time() - started, 1)}


def fit(gap: np.ndarray, d2: np.ndarray, pooled: list[dict] | None = None) -> list[dict]:
    """Scale per gap bucket; a bucket with < MIN_SAMPLES uses the pooled row (or 1)."""
    finite = np.isfinite(d2)
    gap, d2 = gap[finite], d2[finite]
    rows, lower = [], 1
    for index, edge in enumerate(GAP_EDGES):
        selected = (gap >= lower) & ((gap <= edge) if edge is not None else True)
        n = int(selected.sum())
        if n >= MIN_SAMPLES:
            q95 = float(np.quantile(d2[selected], 0.95))
            row = {"max_gap": edge, "scale": q95 / GATE, "samples": n, "q95_d2": q95,
                   "coverage_before": float((d2[selected] <= GATE).mean()), "source": "own"}
        else:
            row = {"max_gap": edge, "scale": pooled[index]["scale"] if pooled else 1.0, "samples": n,
                   "q95_d2": None, "coverage_before": None,
                   "source": "pooled" if pooled else "identity"}
        rows.append(row)
        lower = (edge or 0) + 1
    return rows


def summarize(methods: list[str], datasets: list[str]) -> None:
    lines = ["# Association covariance recalibration (early-stopping split, YOLOXx-r)", "",
             f"Scale = q95(d^2) / {GATE:.4f} of the true detection of established tracks "
             f"(>= {MIN_OBSERVATIONS} updates), per gap bucket (frames since the last update).", ""]
    for method in methods:
        fitted, data = {}, {}
        for dataset in datasets:
            path = OUT_DIR / f"{method}_{dataset}.npz"
            if not path.exists():
                print(f"missing {path}, skipped")
                continue
            data[dataset] = np.load(path)
        if not data:
            continue
        pooled = fit(np.concatenate([d["gap"] for d in data.values()]),
                     np.concatenate([d["d2"] for d in data.values()]))
        for dataset in ["pooled", *data]:
            if dataset == "pooled":
                rows = pooled
            else:
                rows = fit(data[dataset]["gap"], data[dataset]["d2"], pooled)
                fitted[dataset] = {"gap_scales": rows}
            fitted.setdefault("_pooled", {"gap_scales": pooled})
            lines += [f"## {method} / {dataset}", "",
                      "| gap | samples | coverage at 95% gate before | q95 d^2 | scale |", "|---|---|---|---|---|"]
            lower = 1
            for row in rows:
                name = f"{lower}-{row['max_gap']}" if row["max_gap"] is not None else f"{lower}+"
                coverage = "-" if row["coverage_before"] is None else f"{row['coverage_before']:.3f}"
                q95 = "-" if row["q95_d2"] is None else f"{row['q95_d2']:.1f}"
                lines.append(f"| {name} | {row['samples']} | {coverage} | {q95} | {row['scale']:.2f}"
                             + ("" if row["source"] == "own" else f" ({row['source']})") + " |")
                lower = (row["max_gap"] or 0) + 1
            lines.append("")
        if fitted:
            path = CONFIG_DIR / f"association_calibration_v2_{method}.json"
            path.write_text(json.dumps(fitted, indent=1) + "\n", encoding="utf-8")
            print(f"written {path}")
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written {OUT_DIR / 'summary.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--methods", nargs="*", default=list(DEFAULT_METHODS), choices=list(v2.BASE_METHODS))
    parser.add_argument("--datasets", nargs="*", default=list(v2.DATASETS), choices=v2.DATASETS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--summary_only", action="store_true", help="refit from the saved d^2 files")
    args = parser.parse_args()
    if not args.summary_only:
        pairs = [(m, d) for m in args.methods for d in args.datasets]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for result in pool.map(collect, *zip(*pairs)):
                print(f"done {result}", flush=True)
    summarize(args.methods, args.datasets)


if __name__ == "__main__":
    main()
