"""Fit a calibrated constant Kalman noise model (diagonal Q and R) per dataset.

The baseline answers "is the learned noise better than a fixed noise that was
simply tuned properly?".  For every ground-truth track of the TRAIN split the
detections matched to it (Hungarian, IoU >= 0.5, score >= the tracker's low
threshold) form a measurement sequence with gaps.  R (diagonal) is the mean
squared error of these detections against their GT boxes, i.e. the measurement
noise measured directly.  The tracker's own constant
velocity KF (same F, H and initial P as create_sort_kalman, predict every frame,
update only on matched frames) is run over all tracks in one batch, and the 7
log-variances of diagonal Q are fitted by maximizing the Gaussian likelihood of
the innovations (L-BFGS, autograd).  This is the constant-noise counterpart of
the learned models' objectives.  Fitting R jointly (--r_source ml) is not
identifiable: on DanceTrack and SportsMOT it drives R to zero and moves all
noise into Q.

Writes configs/calibrated_noise_<detector>.json keyed by dataset; pass it to
run_tracker.py with --calibrated_noise_path.  --pooled instead fits ONE Q/R to
all datasets together (configs/calibrated_noise_pooled_<detector>.json, same
values under every dataset key), the counterpart of a single learned model
trained on all four train splits.

Note: the fine-tuned detector was trained on these train sequences, so its
train detections are somewhat better than on val; the learned models were
trained on the same split, so the comparison is like for like.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import analyze_calibration
from analyze_calibration import iou, load_ground_truth, sequences
from run_benchmark_matrix import DATASETS, DETECTORS, ROOT


DETECTIONS_DIR = Path("C:/Projects/.Detections")
MIN_IOU = 0.5
MIN_SCORE = 0.1          # run_tracker.py --low_score_det_threshold
MIN_MATCHES = 2          # a track needs at least one update after its birth
# create_sort_kalman with fixed_r='ocsort': the starting point of the fit.
OCSORT_Q = np.array([1, 1, 1, 1, 0.01, 0.01, 0.0001])
OCSORT_R = np.array([1, 1, 10, 10])
INITIAL_P = np.array([10, 10, 10, 10, 1e4, 1e4, 1e4])
LOG_VARIANCE_RANGE = (-14.0, 25.0)   # variances 1e-6 .. 7e10


def to_z(tlbr: np.ndarray) -> np.ndarray:
    """(N, 4) tlbr -> (N, 4) KF measurement (cx, cy, area, w/h), as utils.tlbr_to_z."""
    w = tlbr[:, 2] - tlbr[:, 0]
    h = tlbr[:, 3] - tlbr[:, 1]
    return np.stack([tlbr[:, 0] + w / 2, tlbr[:, 1] + h / 2, w * h, w / (h + 1e-6)], axis=1)


def matched_sequences(dataset: str, detector: str, split: str) -> tuple[list[np.ndarray], np.ndarray]:
    """Per GT track (T, 5) rows of [frame offset, z] for frames with a matched detection,
    plus the (M, 4) measurement errors z(detection) - z(GT) of all matches."""
    tracks, errors = [], []
    for seq in sequences(dataset, split):
        gt = load_ground_truth(dataset, split, seq)
        detections = np.loadtxt(DETECTIONS_DIR / detector / dataset / f"{seq}.txt", delimiter=",", ndmin=2)
        detections = detections[detections[:, 5] >= MIN_SCORE]
        per_id: dict[int, list] = {}
        for frame, (ids, boxes) in gt.items():
            dets = detections[detections[:, 0] == frame, 1:5]
            if not len(dets):
                continue
            overlaps = iou(boxes, dets)
            rows, cols = linear_sum_assignment(-overlaps)
            for row, col in zip(rows, cols):
                if overlaps[row, col] >= MIN_IOU:
                    per_id.setdefault(int(ids[row]), []).append((frame, dets[col]))
                    errors.append(to_z(dets[col:col + 1])[0] - to_z(boxes[row:row + 1])[0])
        for matches in per_id.values():
            if len(matches) < MIN_MATCHES:
                continue
            matches.sort(key=lambda item: item[0])
            frames = np.array([frame for frame, _ in matches], dtype=float)
            z = to_z(np.stack([box for _, box in matches]))
            tracks.append(np.column_stack([frames - frames[0], z]))
    return tracks, np.asarray(errors)


def batch(tracks: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense (N, T, 4) measurements and (N, T) observed mask, frame offset = time index."""
    length = int(max(track[-1, 0] for track in tracks)) + 1
    z = np.zeros((len(tracks), length, 4))
    observed = np.zeros((len(tracks), length), dtype=bool)
    for index, track in enumerate(tracks):
        steps = track[:, 0].astype(int)
        z[index, steps] = track[:, 1:]
        observed[index, steps] = True
    return torch.from_numpy(z), torch.from_numpy(observed)


def innovation_nll(log_q: torch.Tensor, log_r: torch.Tensor,
                   z: torch.Tensor, observed: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Mean Gaussian NLL of all post-birth innovations of the batched KF."""
    count, length, _ = z.shape
    F = torch.eye(7, dtype=z.dtype)
    F[0, 4] = F[1, 5] = F[2, 6] = 1
    # Bounded log-variances keep L-BFGS line-search probes numerically finite.
    Q = torch.diag(log_q.clamp(*LOG_VARIANCE_RANGE).exp())
    R = torch.diag(log_r.clamp(*LOG_VARIANCE_RANGE).exp())
    eye = torch.eye(7, dtype=z.dtype)
    x = torch.zeros(count, 7, dtype=z.dtype)
    x[:, :4] = z[:, 0]
    P = torch.diag(torch.as_tensor(INITIAL_P, dtype=z.dtype)).expand(count, 7, 7).clone()
    total, updates = z.new_zeros(()), 0
    for t in range(1, length):
        x = x @ F.T
        P = F @ P @ F.T + Q
        rows = observed[:, t]
        if not rows.any():
            continue
        S = P[rows, :4, :4] + R
        innovation = z[rows, t] - x[rows, :4]
        chol = torch.linalg.cholesky(S)
        solved = torch.cholesky_solve(innovation.unsqueeze(-1), chol).squeeze(-1)
        nis = (innovation * solved).sum(-1)
        logdet = 2 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
        total = total + 0.5 * (nis + logdet + 4 * np.log(2 * np.pi)).sum()
        updates += int(rows.sum())
        # K = P H^T S^-1, i.e. K^T = S^-1 (H P); S is symmetric.
        gain = torch.cholesky_solve(P[rows, :4, :], chol).transpose(-1, -2)   # (n, 7, 4)
        x = x.clone()
        x[rows] = x[rows] + (gain @ innovation.unsqueeze(-1)).squeeze(-1)
        # Joseph form (I-KH) P (I-KH)^T + K R K^T stays symmetric positive definite.
        IKH = eye.clone().expand(len(gain), 7, 7).clone()
        IKH[:, :, :4] -= gain
        P_rows = IKH @ P[rows] @ IKH.transpose(-1, -2) + gain @ R @ gain.transpose(-1, -2)
        P = P.clone()
        P[rows] = 0.5 * (P_rows + P_rows.transpose(-1, -2))
    return total / max(updates, 1), updates


def fit(datasets: list[str], detector: str, split: str, iterations: int, r_source: str) -> dict:
    """Fit one constant Q (and R) to the given datasets, each weighted equally:
    the loss is the mean over datasets of each dataset's mean innovation NLL and,
    for r_source 'gt', R is the mean over datasets of the mean squared error."""
    started = time.perf_counter()
    data = []
    for dataset in datasets:
        tracks, errors = matched_sequences(dataset, detector, split)
        data.append((dataset, len(tracks), errors, *batch(tracks)))

    def loss(log_q, log_r):
        values = [innovation_nll(log_q, log_r, z, observed) for *_, z, observed in data]
        return sum(value for value, _ in values) / len(values), [n for _, n in values], values

    with torch.no_grad():
        start_nll, updates, _ = loss(torch.tensor(np.log(OCSORT_Q)), torch.tensor(np.log(OCSORT_R)))
    log_q = torch.tensor(np.log(OCSORT_Q), requires_grad=True)
    if r_source == "gt":
        # Measurement noise is observable directly: mean squared detection error vs GT.
        mean_squared = np.mean([np.mean(errors ** 2, axis=0) for _, _, errors, *_ in data], axis=0)
        log_r = torch.tensor(np.log(mean_squared))
        parameters = [log_q]
    else:
        log_r = torch.tensor(np.log(OCSORT_R), requires_grad=True)
        parameters = [log_q, log_r]
    optimizer = torch.optim.LBFGS(parameters, lr=1, max_iter=iterations,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        value, _, _ = loss(log_q, log_r)
        value.backward()
        return value

    optimizer.step(closure)
    with torch.no_grad():
        final_nll, _, per_dataset = loss(log_q, log_r)
    q = log_q.clamp(*LOG_VARIANCE_RANGE).exp().detach().numpy()
    r = log_r.clamp(*LOG_VARIANCE_RANGE).exp().detach().numpy()
    tracks = sum(count for _, count, *_ in data)
    print(f"{'+'.join(datasets)}: {tracks} tracks, {sum(updates)} updates, NLL {start_nll:.2f} (OC-SORT) "
          f"-> {final_nll:.2f} in {time.perf_counter() - started:.0f}s\n"
          + (f"  per dataset {dict(zip(datasets, (round(float(v), 2) for v, _ in per_dataset)))}\n"
             if len(datasets) > 1 else "")
          + f"  Q diag {np.array2string(q, precision=4)}\n  R diag {np.array2string(r, precision=4)}",
          flush=True)
    return {
        "Q": np.diag(q).tolist(),
        "R": np.diag(r).tolist(),
        "fit": {
            "split": split, "detector": detector, "r_source": r_source, "datasets": datasets,
            "tracks": tracks, "updates": sum(updates),
            "nll_ocsort": float(start_nll), "nll_fitted": float(final_nll),
            "nll_fitted_per_dataset": {d: float(v) for d, (v, _) in zip(datasets, per_dataset)},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
    parser.add_argument("--detector", default=DETECTORS[0])
    parser.add_argument("--split", default="train")
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--r_source", choices=["gt", "ml"], default="gt",
                        help="gt: R = mean squared detection-vs-GT error, only Q is fitted (default); "
                             "ml: fit R jointly with Q (degenerates to R -> 0 on DanceTrack/SportsMOT)")
    parser.add_argument("--pooled", action="store_true",
                        help="fit ONE Q/R to all --datasets (equal weight per dataset), the "
                             "counterpart of a single learned model; written under every dataset key")
    parser.add_argument("--output", default=None)
    parser.add_argument("--datasets_dir", default=None,
                        help="root with <Dataset>/<split>/<seq>/gt (default: analyze_calibration.DATASETS_DIR); "
                             "e.g. C:/Projects/.Splits-v2/noise-model to fit on the v2 noise-model train frames")
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    if args.datasets_dir:
        # sequences() / load_ground_truth() read this module global at call time.
        analyze_calibration.DATASETS_DIR = Path(args.datasets_dir)

    name = "calibrated_noise_pooled" if args.pooled else "calibrated_noise"
    output = Path(args.output or ROOT / "configs" / f"{name}_{args.detector.lower()}.json")
    fitted = json.loads(output.read_text()) if output.exists() else {}
    output.parent.mkdir(exist_ok=True)
    if args.pooled:
        result = fit(list(args.datasets), args.detector, args.split, args.iterations, args.r_source)
        fitted.update({dataset: result for dataset in args.datasets})
        output.write_text(json.dumps(fitted, indent=2))
    for dataset in [] if args.pooled else args.datasets:
        fitted[dataset] = fit([dataset], args.detector, args.split, args.iterations, args.r_source)
        output.write_text(json.dumps(fitted, indent=2))
    print(f"written to {output}")


if __name__ == "__main__":
    main()
