"""How often can the Kalman covariance change an association decision? (v2 protocol)

For each method and dataset this reruns the tracker exactly as run_v2_matrix.py
does (same flags, frozen detection thresholds, YOLOXx-r, v2 val split) and
watches every association call (all phases, both passes of the mature-track
cascade) through the tracker's association observer.  Tracking itself is not
changed.

Per association call and per track row:
  candidates   detections that pass the IoU gate (and the Mahalanobis gate, if on)
  ambiguous    the row has 2+ candidates
  in conflict  the row is ambiguous, or one of its candidates is also a candidate
               of another track (the assignment has a real choice to make)
Counterfactual: the same call is solved again on the cost without the
Mahalanobis term (IoU + direction only, same invalid-pair handling as the
tracker).  A row's decision is "changed by the covariance" when its assigned
detection (or being unassigned) differs between the two solutions.  The
counterfactual is local to the call: later calls see the real decisions.

Ground truth labels a decision only to judge it: before the frame, a track
represents the GT identity it was last correctly attributed to
(analyze_tracking.AssociationAttribution); the decision is correct when the
row receives that identity's detection (oracle GT/detection Hungarian, IoU >=
0.5), or stays unassigned when that identity has no detection.  Rows whose
track has no GT identity are unlabeled.

  python analyze_association_ambiguity.py                 # default methods, all datasets
  python analyze_association_ambiguity.py --jobs 4 --methods v2_ocsort v2_hybrid_q7_s42
  python analyze_association_ambiguity.py --summary_only  # rebuild the tables

One JSON per (method, dataset) goes to benchmark_results/v2_val/ambiguity/raw/;
finished pairs are skipped, so the command can be restarted.  Tables:
ambiguity.md / ambiguity.csv in the same folder.
"""

from __future__ import annotations

import argparse
import configparser
import csv
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import run_v2_matrix as v2

OUT_DIR = v2.RESULTS_ROOT / "ambiguity"
RAW_DIR = OUT_DIR / "raw"
DEFAULT_METHODS = ("v2_ocsort", "v2_fitted", "v2_hybrid_q7_s42")
ALL_METHODS = {**v2.MAIN_METHODS, **v2.MAHAL_METHODS, **v2.MASKED_METHODS, **v2.MOTION_METHODS}
MATCH_IOU = 0.5
MAX_FRAMES = None  # set by --max_frames (smoke test only)


def solve(cost: np.ndarray, valid: np.ndarray, legacy: bool) -> dict[int, int]:
    """Row -> column of the tracker's assignment rule (invalid pairs removed)."""
    from utils import assignment
    matrix = cost if legacy else np.where(valid, cost, 1e6)
    matched, _, _ = assignment(matrix)
    return {int(i): int(j) for i, j in matched if valid[i, j]}


class Observer:
    """Collects ambiguity and counterfactual statistics of one sequence."""

    def __init__(self, tracker):
        self.tracker = tracker
        self.counts = Counter()
        self.track_to_gt: dict[int, int] = {}
        self.gt_to_det: dict[int, int] = {}
        self.det_ids: set[int] = set()

    def begin_frame(self, track_to_gt, gt_to_det):
        self.track_to_gt = dict(track_to_gt)
        self.gt_to_det = dict(gt_to_det)
        self.det_ids = set(gt_to_det.values())

    def _label(self, track_id: int, detection: int | None) -> bool | None:
        gt_id = self.track_to_gt.get(track_id)
        if gt_id is None:
            return None
        return detection == self.gt_to_det.get(gt_id)

    def __call__(self, *, phase, tracks, detection_indices, valid_pairs, iou, direction_cost,
                 base_cost, **_):
        if not len(tracks) or not len(detection_indices):
            return
        config = self.tracker.config
        valid = np.asarray(valid_pairs, dtype=bool)
        # The tracker's cost without the Mahalanobis term (see OCSORTTracker.associate).
        no_previous = np.array([(np.asarray(t.k_last_observation) == [0, 0, 1, 1]).all() for t in tracks])
        direction_weight = np.where(no_previous[:, None], 0.0, config.association_speed_direction_coefficient)
        plain_cost = config.association_iou_coefficient * (1 - iou) + direction_weight * direction_cost
        legacy = config.legacy_post_assignment_iou_gate
        cost = np.asarray(base_cost, dtype=float)
        mahalanobis_term = np.where(valid, cost - plain_cost, 0.0)
        self.counts["max_abs_mahalanobis_term"] = max(self.counts["max_abs_mahalanobis_term"],
                                                       float(np.abs(mahalanobis_term).max()))
        actual = solve(cost, valid, legacy)
        without = solve(plain_cost, valid, legacy)

        per_row = valid.sum(axis=1)
        per_col = valid.sum(axis=0)
        detection_indices = np.asarray(detection_indices, dtype=int)
        for row, track in enumerate(tracks):
            if per_row[row] == 0:
                self.counts["rows_no_candidate"] += 1
                continue
            ambiguous = per_row[row] >= 2
            conflict = ambiguous or bool((per_col[valid[row]] >= 2).any())
            chosen = detection_indices[actual[row]] if row in actual else None
            chosen_without = detection_indices[without[row]] if row in without else None
            correct = self._label(track.id, None if chosen is None else int(chosen))
            kind = "conflict" if conflict else "free"
            self.counts["rows"] += 1
            self.counts[f"rows_p{phase}"] += 1
            self.counts["rows_ambiguous"] += int(ambiguous)
            self.counts[f"rows_{kind}"] += 1
            if correct is not None:
                self.counts[f"labeled_{kind}"] += 1
                self.counts[f"wrong_{kind}"] += int(not correct)
            if chosen != chosen_without:
                self.counts["changed"] += 1
                correct_without = self._label(track.id, None if chosen_without is None else int(chosen_without))
                if correct is None or correct_without is None:
                    self.counts["changed_unlabeled"] += 1
                elif correct and not correct_without:
                    self.counts["changed_fixed"] += 1
                elif correct_without and not correct:
                    self.counts["changed_broken"] += 1
                else:
                    self.counts["changed_neutral"] += 1


def analyse_pair(method: str, dataset: str) -> dict:
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # 0/0 aspect ratio of degenerate boxes
    import run_tracker
    from analyze_tracking import AssociationAttribution, load_gt, oracle_gt_detection_matches
    from ocsort import OCSORTTracker

    tracker_name = f"amb_{method}_{dataset.lower()}"
    args = run_tracker.parse_args([
        "--dataset", dataset, "--split", "val",
        "--datasets_dir", str(v2.DATASETS_DIR), "--detections_dir", str(v2.DETECTIONS_DIR),
        "--detector_name", v2.DETECTOR, "--tracker_name", tracker_name,
        *v2.with_thresholds(ALL_METHODS[method], dataset),
    ])
    motion_engine = run_tracker.build_shared_motion_engine(args, 1)
    counts, started = Counter(), time.time()
    for seq in run_tracker.collect_seqs(args):
        seq_dir = Path(args.datasets_dir) / dataset / "val" / seq
        info = configparser.ConfigParser()
        info.read(seq_dir / "seqinfo.ini")
        section = info["Sequence"]
        config = run_tracker.tracker_config(args, section["imWidth"], section["imHeight"], log_path=None)
        config["collect_association_diagnostics"] = True  # read by AssociationAttribution only
        tracker = OCSORTTracker(config, motion_engine=motion_engine, association_engine=None)
        detections = np.atleast_2d(np.loadtxt(run_tracker.detection_file_path(args, seq), delimiter=","))
        gt = load_gt(str(seq_dir), dataset in ("MOT17", "MOT20"))
        attribution = AssociationAttribution(MATCH_IOU)
        observer = Observer(tracker)
        frames = int(section["seqLength"]) if MAX_FRAMES is None else min(MAX_FRAMES, int(section["seqLength"]))
        for frame in range(1, frames + 1):
            frame_dets = detections[detections[:, 0] == frame][:, 1:]
            gt_to_det, _ = oracle_gt_detection_matches(gt.get(frame, []), frame_dets, MATCH_IOU)
            observer.begin_frame(attribution.track_to_gt, gt_to_det)
            tracker.update(frame_dets, association_observer=observer)
            attribution.consume_frame(frame, gt.get(frame, []), frame_dets,
                                      tracker.last_association_diagnostics, tracker)
        maximum = max(counts["max_abs_mahalanobis_term"], observer.counts.pop("max_abs_mahalanobis_term", 0.0))
        counts.update(observer.counts)
        counts["max_abs_mahalanobis_term"] = maximum
        counts["sequences"] += 1
        print(f"[{method}/{dataset}] {seq} done", flush=True)
    result = {"method": method, "dataset": dataset, "seconds": round(time.time() - started, 1),
              "max_frames": MAX_FRAMES, "counts": dict(counts)}
    if MAX_FRAMES is None:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        (RAW_DIR / f"{method}_{dataset}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def share(numerator, denominator) -> float:
    return numerator / denominator if denominator else float("nan")


def summarize() -> None:
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RAW_DIR.glob("*.json"))]
    if not results:
        raise SystemExit(f"no results in {RAW_DIR}")
    order = {m: i for i, m in enumerate(ALL_METHODS)}
    results.sort(key=lambda r: (v2.DATASETS.index(r["dataset"]), order.get(r["method"], 99)))
    rows = []
    for r in results:
        c = Counter(r["counts"])
        rows.append({
            "method": r["method"], "dataset": r["dataset"], "decisions": c["rows"],
            "ambiguous": share(c["rows_ambiguous"], c["rows"]),
            "in_conflict": share(c["rows_conflict"], c["rows"]),
            "error_free": share(c["wrong_free"], c["labeled_free"]),
            "error_conflict": share(c["wrong_conflict"], c["labeled_conflict"]),
            "errors_in_conflict": share(c["wrong_conflict"], c["wrong_conflict"] + c["wrong_free"]),
            "changed": share(c["changed"], c["rows"]), "changed_n": c["changed"],
            "fixed": c["changed_fixed"], "broken": c["changed_broken"],
            "neutral": c["changed_neutral"], "unlabeled": c["changed_unlabeled"],
            "max_mahalanobis_term": c["max_abs_mahalanobis_term"],
        })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "ambiguity.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Association ambiguity and the effect of the Mahalanobis term (v2 val, YOLOXx-r)", "",
             "decisions: track rows with at least one valid candidate, over all association calls.  "
             "ambiguous: 2+ candidates.  in conflict: ambiguous or sharing a candidate with another track.  "
             "error: wrong decisions among GT-labeled rows.  changed: rows whose decision differs when the "
             "same call is solved without the Mahalanobis term; fixed/broken: the covariance term made a "
             "wrong decision right / a right decision wrong.", "",
             "| Dataset | Method | decisions | ambiguous | in conflict | error (free) | error (conflict) "
             "| errors in conflict | changed | fixed / broken / neutral / unlabeled |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    pct = lambda x: "-" if x != x else f"{100 * x:.2f}%"
    for row in rows:
        lines.append(f"| {row['dataset']} | {row['method']} | {row['decisions']:,} | {pct(row['ambiguous'])} "
                     f"| {pct(row['in_conflict'])} | {pct(row['error_free'])} | {pct(row['error_conflict'])} "
                     f"| {pct(row['errors_in_conflict'])} | {pct(row['changed'])} ({row['changed_n']:,}) "
                     f"| {row['fixed']} / {row['broken']} / {row['neutral']} / {row['unlabeled']} |")
    (OUT_DIR / "ambiguity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    global MAX_FRAMES
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS), choices=sorted(ALL_METHODS))
    parser.add_argument("--datasets", nargs="+", default=list(v2.DATASETS), choices=v2.DATASETS)
    parser.add_argument("--jobs", type=int, default=4, help="parallel (method, dataset) processes")
    parser.add_argument("--rerun", action="store_true", help="recompute finished pairs")
    parser.add_argument("--summary_only", action="store_true")
    parser.add_argument("--max_frames", type=int, default=None,
                        help="smoke test: only the first N frames per sequence (not saved)")
    args = parser.parse_args()
    MAX_FRAMES = args.max_frames
    if args.summary_only:
        summarize()
        return
    pairs = [(m, d) for d in args.datasets for m in args.methods
             if args.rerun or MAX_FRAMES is not None or not (RAW_DIR / f"{m}_{d}.json").exists()]
    print(f"{len(pairs)} (method, dataset) pairs to analyse", flush=True)
    if MAX_FRAMES is not None:
        for m, d in pairs:
            print(json.dumps(analyse_pair(m, d)["counts"], indent=1))
        return
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {pool.submit(analyse_pair, m, d): (m, d) for m, d in pairs}
        for future in as_completed(futures):
            r = future.result()
            print(f"finished {r['method']}/{r['dataset']} in {r['seconds']:.0f}s", flush=True)
    summarize()


if __name__ == "__main__":
    main()
