"""Compare detection quality (vs GT) on train vs val sequences, per detector and dataset."""
import sys, json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu
sys.path.insert(0, ".")
from analyze_calibration import iou, load_ground_truth, sequences

DET = Path("C:/Projects/.Detections")
MIN_IOU, MIN_SCORE = 0.5, 0.1

def seq_stats(dataset, split, seq, detector):
    path = DET / detector / dataset / f"{seq}.txt"
    if not path.exists():
        return None
    gt = load_ground_truth(dataset, split, seq)
    d = np.loadtxt(path, delimiter=",", ndmin=2)
    d = d[d[:, 5] >= MIN_SCORE]
    n_gt = n_match = 0; ious = []; errs = []
    frames = d[:, 0].astype(int)
    for frame, (ids, boxes) in gt.items():
        n_gt += len(boxes)
        dets = d[frames == frame, 1:5]
        if not len(dets): continue
        ov = iou(boxes, dets)
        r, c = linear_sum_assignment(-ov)
        for i, j in zip(r, c):
            if ov[i, j] < MIN_IOU: continue
            n_match += 1; ious.append(ov[i, j])
            g, b = boxes[i], dets[j]
            gw, gh = g[2]-g[0], g[3]-g[1]; bw, bh = b[2]-b[0], b[3]-b[1]
            errs.append([((b[0]+b[2])-(g[0]+g[2]))/2/gw, ((b[1]+b[3])-(g[1]+g[3]))/2/gh,
                         np.log(bw/gw), np.log(bh/gh)])
    errs = np.array(errs)
    return dict(recall=n_match/max(n_gt,1), iou=float(np.mean(ious)), n=n_match,
                rms=np.sqrt((errs**2).mean(0)).tolist(), errs=errs)

out = {}
for detector in ("YOLOXx-ft", "YOLOXx-r"):
    for dataset in ("MOT17", "MOT20", "DanceTrack", "SportsMOT"):
        rows = {}
        for split in ("train", "val"):
            per = [s for s in (seq_stats(dataset, split, q, detector) for q in sequences(dataset, split)) if s]
            if not per: continue
            allerr = np.concatenate([p["errs"] for p in per])
            rows[split] = dict(
                seqs=len(per), matches=int(sum(p["n"] for p in per)),
                recall=float(np.average([p["recall"] for p in per])),
                miou=float(np.average([p["iou"] for p in per])),
                rms_pos=float(np.sqrt((allerr[:, :2]**2).mean())),
                rms_size=float(np.sqrt((allerr[:, 2:]**2).mean())),
                q95_pos=float(np.quantile(np.abs(allerr[:, :2]), 0.95)),
                seq_iou=[p["iou"] for p in per], seq_recall=[p["recall"] for p in per])
        if len(rows) == 2:
            tr, va = rows["train"], rows["val"]
            p_iou = mannwhitneyu(tr["seq_iou"], va["seq_iou"]).pvalue if min(tr["seqs"], va["seqs"]) >= 3 else float("nan")
            p_rec = mannwhitneyu(tr["seq_recall"], va["seq_recall"]).pvalue if min(tr["seqs"], va["seqs"]) >= 3 else float("nan")
            print(f"{detector:10s} {dataset:10s} | " + " | ".join(
                f"{s}: n={rows[s]['seqs']:2d} rec={rows[s]['recall']:.3f} mIoU={rows[s]['miou']:.3f} "
                f"RMSpos={rows[s]['rms_pos']:.4f} RMSsize={rows[s]['rms_size']:.4f} q95pos={rows[s]['q95_pos']:.4f}"
                for s in ("train", "val"))
                + f" | var ratio val/train pos={(va['rms_pos']/tr['rms_pos'])**2:.2f} size={(va['rms_size']/tr['rms_size'])**2:.2f}"
                + f" | MW p(iou)={p_iou:.3g} p(rec)={p_rec:.3g}", flush=True)
        out[f"{detector}/{dataset}"] = {s: {k: v for k, v in r.items()} for s, r in rows.items()}
json.dump(out, open(sys.argv[1], "w"), indent=1)
