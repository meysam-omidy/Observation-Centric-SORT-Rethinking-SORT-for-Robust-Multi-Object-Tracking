"""Paired per-sequence significance of HOTA/AssA/IDF1 differences between methods.

For each (learned method, baseline) pair and dataset, the per-sequence metric
differences (from per_sequence_metrics.csv of run_benchmark_matrix.py) give
  mean difference, a 95% paired bootstrap CI of the mean over sequences,
  wins/losses, and the two-sided Wilcoxon signed-rank p-value.
"All" pools the sequences of every dataset (each sequence weighted equally).
MOT17 (3 val sequences) and MOT20 (2) are too small for any test; their rows
are reported for completeness and their p-values left empty.

Writes <RESULTS_ROOT>/tables/significance.{md,csv}.
"""

from __future__ import annotations

import argparse
import csv

import numpy as np
from scipy.stats import wilcoxon

from run_benchmark_matrix import DATASETS, DETECTORS, RESULTS_ROOT


LEARNED = {
    "method_3_paper_hybrid_q7_ocsort_r": "Learned hybrid (Q7)",
    "method_3_paper_innovation_q7_ctx_robust_ocsort_r": "Learned innovation + context, robust (Q7)",
}
BASELINES = {
    "method_3_fixed_kf_ocsort_r": "Fixed KF (OC-SORT)",
    "method_3_fixed_kf_calibrated": "Fixed KF (fitted per dataset)",
    "method_3_fixed_kf_calibrated_pooled": "Fixed KF (fitted on all)",
    "method_3_fixed_q_confidence_r": "Fixed Q + confidence R",
}
METRICS = ("HOTA", "AssA", "IDF1")
MIN_SEQUENCES_FOR_TEST = 6     # the smallest n at which Wilcoxon can reach p < 0.05
BOOTSTRAP_SAMPLES = 10000


def per_sequence(method: str, dataset: str) -> dict[str, dict[str, float]]:
    path = RESULTS_ROOT / f"{method}_{dataset.lower()}_{DETECTORS[0].lower()}" / "per_sequence_metrics.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {row["sequence"]: {m: 100 * float(row[m]) for m in METRICS}
                for row in csv.DictReader(f) if row["sequence"] != "COMBINED_SEQ"}


def compare(differences: np.ndarray, rng: np.random.Generator) -> dict:
    n = len(differences)
    resampled = rng.choice(differences, size=(BOOTSTRAP_SAMPLES, n), replace=True).mean(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    p_value = None
    if n >= MIN_SEQUENCES_FOR_TEST and np.any(differences != 0):
        p_value = float(wilcoxon(differences, zero_method="wilcox").pvalue)
    return {
        "n": n, "mean_diff": float(differences.mean()), "ci_low": float(low), "ci_high": float(high),
        "wins": int((differences > 0).sum()), "losses": int((differences < 0).sum()), "p_value": p_value,
    }


def main(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    rows = []
    for learned, learned_name in LEARNED.items():
        for baseline, baseline_name in BASELINES.items():
            for metric in METRICS:
                pooled = []
                for dataset in DATASETS:
                    a, b = per_sequence(learned, dataset), per_sequence(baseline, dataset)
                    common = sorted(set(a) & set(b))
                    if not common:
                        continue
                    differences = np.array([a[s][metric] - b[s][metric] for s in common])
                    pooled.append(differences)
                    rows.append({"learned": learned_name, "baseline": baseline_name, "metric": metric,
                                 "dataset": dataset, **compare(differences, rng)})
                if pooled:
                    rows.append({"learned": learned_name, "baseline": baseline_name, "metric": metric,
                                 "dataset": "All", **compare(np.concatenate(pooled), rng)})

    out_dir = RESULTS_ROOT / "tables"
    out_dir.mkdir(exist_ok=True)
    with (out_dir / "significance.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = ["### Paired per-sequence differences (learned - baseline)", "",
             "Mean difference with 95% bootstrap CI over sequences, wins/losses, Wilcoxon p "
             f"(only for n >= {MIN_SEQUENCES_FOR_TEST}; * = p < 0.05).", ""]
    for metric in METRICS:
        lines += [f"#### {metric}", "",
                  "| Learned | Baseline | " + " | ".join(dict.fromkeys(r["dataset"] for r in rows)) + " |",
                  "|---|---|" + "---|" * len(dict.fromkeys(r["dataset"] for r in rows))]
        for learned_name in LEARNED.values():
            for baseline_name in BASELINES.values():
                cells = []
                for row in rows:
                    if (row["learned"], row["baseline"], row["metric"]) != (learned_name, baseline_name, metric):
                        continue
                    p = row["p_value"]
                    p_text = "" if p is None else f", p={p:.3f}{'*' if p < 0.05 else ''}"
                    cells.append(f"{row['mean_diff']:+.2f} [{row['ci_low']:+.2f}, {row['ci_high']:+.2f}] "
                                 f"{row['wins']}/{row['losses']}{p_text}")
                lines.append(f"| {learned_name} | {baseline_name} | " + " | ".join(cells) + " |")
        lines.append("")
    text = "\n".join(lines)
    (out_dir / "significance.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"written to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())
