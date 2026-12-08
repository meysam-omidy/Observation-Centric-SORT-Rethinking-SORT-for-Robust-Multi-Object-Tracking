"""Build the v2 data split (COCO-detector protocol, decided 2026-12-04).

Nothing in C:/Projects/.Datasets or C:/Projects/.Detections is modified; only
metadata (gt/gt.txt, seqinfo.ini) and evaluation detection files are written.

MOT17 / MOT20: every official train sequence (7 / 4) is split in time, as in the
ByteTrack / OC-SORT "half-val" protocol.  With L frames and half = L // 2:
    noise-model train   frames 1 .. half - S
    early stopping      frames half - S + 1 .. half      (S = max(10% of L, 60))
    validation          frames half + 1 .. L
DanceTrack / SportsMOT: every 5th official train sequence (sorted, starting at the
3rd) is held out for early stopping; the official val sequences are the validation.

Output (default C:/Projects/.Splits-v2):
    noise-model/<Dataset>/train/<seq>/{gt/gt.txt, seqinfo.ini}   -> --data_root for
    noise-model/<Dataset>/val/<seq>/...  (= EARLY STOPPING)          train_adaptive_kalman_real.py
    tracking/<Dataset>/val/<seq>/...     -> --datasets_dir for run_tracker.py (validation)
    detections/<detector>/<Dataset>/<seq>.txt -> --detections_dir for validation tracking;
        MOT files are cropped to the validation frames (frame numbers are NOT changed,
        so the tracker sees no detections and TrackEval no GT in the first half)
    split_v2.json   the exact frame ranges / sequence lists
GT and seqinfo keep the original frame numbers and seqLength.  The noise model's
training reads the ORIGINAL detection files (only frames with GT are used).
"""
from __future__ import annotations

import argparse
import configparser
import json
import os
import shutil
from pathlib import Path

import numpy as np

DATASETS_DIR = Path("C:/Projects/.Datasets")
DETECTIONS_DIR = Path("C:/Projects/.Detections")
MOT = ("MOT17", "MOT20")
FULL = ("DanceTrack", "SportsMOT")
EVAL_DETECTORS = ("YOLOXx-r", "YOLOXx-ft", "YOLO11x", "YOLOXs")
MIN_STOP_FRAMES = 60          # > one 50-frame training window
STOP_FRACTION = 0.10
HOLDOUT_EVERY, HOLDOUT_OFFSET = 5, 2


def seq_length(seq_dir: Path) -> int:
    config = configparser.ConfigParser()
    config.read(seq_dir / "seqinfo.ini")
    return int(config["Sequence"]["seqLength"])


def write_sequence(src: Path, dst: Path, first: int | None = None, last: int | None = None) -> int:
    """Copy seqinfo.ini and gt.txt (rows with first <= frame <= last). Returns GT rows kept."""
    (dst / "gt").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "seqinfo.ini", dst / "seqinfo.ini")
    lines = (src / "gt" / "gt.txt").read_text().splitlines()
    if first is not None:
        lines = [line for line in lines if line.strip() and first <= int(float(line.split(",")[0])) <= last]
    (dst / "gt" / "gt.txt").write_text("\n".join(lines) + "\n")
    return len(lines)


def write_detections(dataset: str, seq: str, out: Path, first: int | None = None) -> list[str]:
    """Evaluation detections for every detector that has this sequence."""
    written = []
    for detector in EVAL_DETECTORS:
        src = DETECTIONS_DIR / detector / dataset / f"{seq}.txt"
        if not src.exists():
            continue
        dst = out / "detections" / detector / dataset / f"{seq}.txt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        if first is None:
            try:
                os.link(src, dst)                   # same drive: no extra space
            except OSError:
                shutil.copy2(src, dst)
        else:
            dets = np.loadtxt(src, delimiter=",", ndmin=2)
            dets = dets[dets[:, 0] >= first]
            np.savetxt(dst, dets, delimiter=",", fmt=["%d", "%.2f", "%.2f", "%.2f", "%.2f", "%.5f"])
        written.append(detector)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default="C:/Projects/.Splits-v2")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; delete it first to rebuild")
    manifest = {"protocol": __doc__.split("\n\n")[1], "datasets": {}}

    for dataset in MOT:
        entry = manifest["datasets"][dataset] = {}
        seqs = sorted({p.name for split in ("train", "val") for p in (DATASETS_DIR / dataset / split).iterdir() if p.is_dir()})
        for seq in seqs:
            src = next(DATASETS_DIR / dataset / split / seq for split in ("train", "val")
                       if (DATASETS_DIR / dataset / split / seq).is_dir())
            length = seq_length(src)
            half = length // 2
            stop = max(round(STOP_FRACTION * length), MIN_STOP_FRAMES)
            ranges = {"train": (1, half - stop), "stop": (half - stop + 1, half), "val": (half + 1, length)}
            rows = {
                "train": write_sequence(src, out / "noise-model" / dataset / "train" / seq, *ranges["train"]),
                "stop": write_sequence(src, out / "noise-model" / dataset / "val" / seq, *ranges["stop"]),
                "val": write_sequence(src, out / "tracking" / dataset / "val" / seq, *ranges["val"]),
            }
            detectors = write_detections(dataset, seq, out, first=half + 1)
            entry[seq] = {"length": length, "frames": ranges, "gt_rows": rows, "eval_detectors": detectors}
            print(f"{dataset} {seq}: L={length} train {ranges['train']} stop {ranges['stop']} "
                  f"val {ranges['val']} | eval dets {detectors}")

    for dataset in FULL:
        train = sorted(p.name for p in (DATASETS_DIR / dataset / "train").iterdir() if p.is_dir())
        stop = train[HOLDOUT_OFFSET::HOLDOUT_EVERY]
        val = sorted(p.name for p in (DATASETS_DIR / dataset / "val").iterdir() if p.is_dir())
        for seq in train:
            split = "val" if seq in stop else "train"
            write_sequence(DATASETS_DIR / dataset / "train" / seq, out / "noise-model" / dataset / split / seq)
        missing = {}
        for seq in val:
            write_sequence(DATASETS_DIR / dataset / "val" / seq, out / "tracking" / dataset / "val" / seq)
            have = write_detections(dataset, seq, out)
            for detector in set(EVAL_DETECTORS) - set(have):
                missing.setdefault(detector, []).append(seq)
        manifest["datasets"][dataset] = {"train": [s for s in train if s not in stop], "stop": stop,
                                         "val": val, "eval_detectors_missing": missing}
        print(f"{dataset}: train {len(train) - len(stop)}, early stop {len(stop)} {stop}, val {len(val)}"
              + (f" | missing eval dets {{{', '.join(f'{k}: {len(v)}' for k, v in missing.items())}}}" if missing else ""))

    (out / "split_v2.json").write_text(json.dumps(manifest, indent=1))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
