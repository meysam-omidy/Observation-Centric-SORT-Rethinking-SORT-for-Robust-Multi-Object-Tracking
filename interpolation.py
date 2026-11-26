"""Linear gap interpolation of tracker outputs (port of OC-SORT tools/interpolation.py dti).

For every track with more than `min_length` output frames, each gap of
1 < gap < `max_gap` frames between two consecutive outputs is filled with boxes
linearly interpolated between them (score 1).  Same defaults as OC-SORT's
published test results (n_min=25, n_dti=20).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

MIN_LENGTH = 25
MAX_GAP = 20


def interpolate(results: np.ndarray, min_length: int = MIN_LENGTH, max_gap: int = MAX_GAP) -> np.ndarray:
    """(N, >=7) MOT rows [frame, id, x, y, w, h, score, ...] -> rows with gaps filled, sorted by frame."""
    results = np.asarray(results, dtype=float).reshape(-1, results.shape[-1] if results.ndim > 1 else 10)
    filled = [results]
    for track_id in np.unique(results[:, 1]):
        track = results[results[:, 1] == track_id]
        track = track[np.argsort(track[:, 0])]
        if len(track) <= min_length:
            continue
        for left, right in zip(track[:-1], track[1:]):
            gap = int(right[0] - left[0])
            if not 1 < gap < max_gap:
                continue
            steps = np.arange(1, gap)[:, None] / gap
            rows = np.tile(left, (gap - 1, 1))
            rows[:, 0] = left[0] + np.arange(1, gap)
            rows[:, 2:6] = left[2:6] + steps * (right[2:6] - left[2:6])
            rows[:, 6] = 1.0
            filled.append(rows)
    out = np.vstack(filled)
    return out[np.lexsort((out[:, 1], out[:, 0]))]


def interpolate_file(source: Path, target: Path, **kwargs) -> int:
    """Interpolate one MOT txt file; returns the number of added rows."""
    text = Path(source).read_text().strip()
    if not text:
        Path(target).write_text("")
        return 0
    results = np.loadtxt(source, delimiter=",", ndmin=2)
    out = interpolate(results, **kwargs)
    lines = [f"{int(r[0])},{int(r[1])},{r[2]:.1f},{r[3]:.1f},{r[4]:.1f},{r[5]:.1f},{r[6]:.1f},-1,-1,-1"
             for r in out]
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    Path(target).write_text("\n".join(lines) + "\n")
    return len(out) - len(results)
