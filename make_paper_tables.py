"""Build the paper tables from run_benchmark_matrix.py's benchmark_summary.csv.

Writes Markdown (for reading) and LaTeX booktabs (for the paper) versions of
  1. main:        noise models x datasets (HOTA, AssA, IDF1, IDSW), valid fixed R throughout
  2. ablation:    Q source x R source for hybrid_q7 (HOTA per dataset + mean)
  3. r_scale:     each learned model unscaled vs with R scaled by R_SCALE
  4. calibration: innovation NLL, 95% coverage and sharpness per dataset, from
                  analyze_calibration.py's calibration.csv
into <RESULTS_ROOT>/tables/.  Missing runs are shown as "-", so the script can
be rerun while the matrix is still filling in.  Best value per column is bold.
"""

from __future__ import annotations

import csv
import sys

import numpy as np

from significance_tests import compare, per_sequence
from run_benchmark_matrix import (CONSUMER_BASES, CONSUMER_DATASETS, CONSUMER_METHODS, DATASETS,
                                  R_SCALE, RESULTS_ROOT)


MODEL_NAMES = {
    "method_3_base": "Learned (thesis base, Q4)",
    "method_3_paper_thesis_proxy": "Learned proxy (Q4)",
    "method_3_paper_innovation_q7": "Learned innovation, no labels (Q7)",
    "method_3_paper_hybrid_q7": "Learned hybrid (Q7)",
    "method_3_paper_innovation_q7_ctx_robust": "Learned innovation + context, robust (Q7)",
}
# Every row uses a valid fixed R (OC-SORT) wherever a fixed R is involved.
MAIN_ROWS = {
    "method_3_fixed_kf_ocsort_r": "Fixed KF (OC-SORT Q, R)",
    "method_3_fixed_kf_calibrated": "Fixed KF (Q, R fitted per dataset)",
    "method_3_fixed_kf_calibrated_pooled": "Fixed KF (one Q, R fitted on all datasets)",
    "method_3_fixed_q_confidence_r": "Fixed Q + confidence R",
    **{f"{method}_ocsort_r": name for method, name in MODEL_NAMES.items()},
}
MAIN_METRICS = ("HOTA", "ASSA", "IDF1", "IDSW")

# (Q source, R source) -> method
ABLATION_ROWS = {
    ("fixed", "SORT fixed"): "method_3_fixed_kf",
    ("learned", "SORT fixed"): "method_3_ablation_learned_q_fixed_r",
    ("fixed", "OC-SORT fixed"): "method_3_fixed_kf_ocsort_r",
    ("learned", "OC-SORT fixed"): "method_3_ablation_learned_q_ocsort_r",
    ("fitted per dataset", "fitted per dataset"): "method_3_fixed_kf_calibrated",
    ("fitted on all", "fitted on all"): "method_3_fixed_kf_calibrated_pooled",
    ("fixed", "confidence"): "method_3_fixed_q_confidence_r",
    ("learned", "confidence"): "method_3_ablation_learned_q_confidence_r",
    ("fixed", "learned"): "method_3_ablation_fixed_q_learned_r",
    ("learned", "learned"): "method_3_paper_hybrid_q7",
    ("fixed", "learned, OC-SORT R in Mahalanobis"): "method_3_ablation_fixed_q_learned_r_ocsort_r",
    ("learned", "learned, OC-SORT R in Mahalanobis"): "method_3_paper_hybrid_q7_ocsort_r",
}

LOWER_IS_BETTER = {"IDSW"}


def load_metrics() -> dict[tuple[str, str], dict[str, str]]:
    path = RESULTS_ROOT / "benchmark_summary.csv"
    with path.open(encoding="utf-8") as f:
        return {
            (row["method"], row["dataset"]): row
            for row in csv.DictReader(f)
            if row["exit_code"] == "0" and row["HOTA"]
        }


def value(metrics, method: str, dataset: str, metric: str) -> float | None:
    row = metrics.get((method, dataset))
    if row is None or not row.get(metric):
        return None
    number = float(row[metric])
    return number if metric == "IDSW" else 100 * number


def mean(values: list[float | None]) -> float | None:
    return sum(values) / len(values) if values and None not in values else None


def fmt(number: float | None, metric: str) -> str:
    if number is None:
        return "-"
    return f"{number:.0f}" if metric == "IDSW" else f"{number:.2f}"


def best_per_column(rows: list[list[float | None]], metrics: list[str]) -> list[float | None]:
    best = []
    for column, metric in enumerate(metrics):
        values = [row[column] for row in rows if row[column] is not None]
        pick = min if metric in LOWER_IS_BETTER else max
        best.append(pick(values) if values else None)
    return best


def render(title: str, label: str, header: list[str], names: list[str],
           rows: list[list[float | None]], metrics: list[str],
           note_md: str | None = None, note_tex: str | None = None) -> tuple[str, str]:
    """Return (markdown, latex) for a table whose numeric cells follow `metrics`;
    the optional note goes under the Markdown title and into the LaTeX caption."""
    best = best_per_column(rows, metrics)

    def cells(row, bold_md, bold_tex):
        out_md, out_tex = [], []
        for number, metric, top in zip(row, metrics, best):
            text = fmt(number, metric)
            is_best = number is not None and number == top
            out_md.append(f"**{text}**" if is_best and bold_md else text)
            out_tex.append(f"\\textbf{{{text}}}" if is_best and bold_tex else text)
        return out_md, out_tex

    md = [f"### {title}", "", *([note_md, ""] if note_md else []), "| " + " | ".join(header) + " |",
          "|" + "---|" * len(header)]
    caption = f"{title}. {note_tex}" if note_tex else title
    tex = [
        "\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{l" + "c" * (len(header) - 1) + "}", "\\toprule",
        " & ".join(header) + " \\\\", "\\midrule",
    ]
    for name, row in zip(names, rows):
        row_md, row_tex = cells(row, True, True)
        md.append("| " + " | ".join([name, *row_md]) + " |")
        tex.append(" & ".join([name, *row_tex]) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(md) + "\n", "\n".join(tex) + "\n"


def main_table(metrics):
    header = ["Noise model"] + [f"{d} {m.replace('ASSA', 'AssA')}" for d in DATASETS for m in MAIN_METRICS] + ["Mean HOTA"]
    column_metrics = [m for _ in DATASETS for m in MAIN_METRICS] + ["HOTA"]
    rows = []
    for method in MAIN_ROWS:
        row = [value(metrics, method, d, m) for d in DATASETS for m in MAIN_METRICS]
        row.append(mean([value(metrics, method, d, "HOTA") for d in DATASETS]))
        rows.append(row)
    note = ("HOTA, AssA and IDF1 are the combined values over all val sequences of a dataset "
            "(TrackEval's COMBINED_SEQ, as reported on the benchmarks), IDSW is the total; "
            "Mean HOTA is the unweighted mean over the four datasets. They differ from the "
            "per-sequence means (each sequence weighted equally) used for the paired tests and "
            "the uncertainty-consumer table: those are about 0.5-2 HOTA higher on DanceTrack and "
            "SportsMOT, and lower on MOT17 (about 10-13) and MOT20 (about 1-2.5). There one "
            "sequence holds most of the ground-truth boxes and also scores highest, so it "
            "dominates the combined value: MOT17-04 (about 85% of the boxes, 88-90 HOTA vs 61-70 "
            "for MOT17-05 and -09) and MOT20-03 (about 93%, 78-79 HOTA vs 73-77 for MOT20-01), "
            "ranges over the rows of this table.")
    note_tex = note.replace("COMBINED_SEQ", "\\texttt{COMBINED\\_SEQ}").replace(
        "the uncertainty-consumer table", "Table~\\ref{tab:consumers}")
    return render("Method 3 with different Kalman noise models (val split, YOLOX-X fine-tuned detections)",
                  "tab:main", header, list(MAIN_ROWS.values()), rows, column_metrics,
                  note_md=note, note_tex=note_tex)


def ablation_table(metrics):
    header = ["Q", "R"] + [f"{d} HOTA" for d in DATASETS] + ["Mean HOTA"]
    column_metrics = ["HOTA"] * (len(DATASETS) + 1)
    names, rows = [], []
    for (q_source, r_source), method in ABLATION_ROWS.items():
        hota = [value(metrics, method, d, "HOTA") for d in DATASETS]
        names.append(f"{q_source} & {r_source}")
        rows.append([*hota, mean(hota)])
    md, tex = render("Ablation of the Q and R sources (hybrid Q7 model)", "tab:qr_ablation",
                     header, names, rows, column_metrics)
    # Markdown has no column separator inside a cell; split the "Q & R" name.
    md = md.replace(" & ", " | ")
    return md, tex


def r_scale_table(metrics):
    header = ["Model"] + [f"{d} x1 / x{R_SCALE}" for d in DATASETS] + ["Mean x1 / x" + R_SCALE]
    lines_md = [f"### Learned models with R unscaled vs scaled by {R_SCALE} (HOTA)", "",
                "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines_tex = [
        "\\begin{table}[t]", "\\centering",
        f"\\caption{{HOTA of the learned models with R unscaled / scaled by {R_SCALE}}}",
        "\\label{tab:r_scale}", "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{l" + "c" * (len(header) - 1) + "}", "\\toprule",
        " & ".join(header) + " \\\\", "\\midrule",
    ]
    # The R-scale runs predate --fixed_r, so they use the default SORT fixed R.
    for method, name in MODEL_NAMES.items():
        pairs = []
        unscaled = [value(metrics, method, d, "HOTA") for d in DATASETS]
        scaled = [value(metrics, f"{method}_r{R_SCALE}", d, "HOTA") for d in DATASETS]
        for a, b in [*zip(unscaled, scaled), (mean(unscaled), mean(scaled))]:
            delta = "" if a is None or b is None else f" ({b - a:+.2f})"
            pairs.append(f"{fmt(a, 'HOTA')} / {fmt(b, 'HOTA')}{delta}")
        lines_md.append("| " + " | ".join([name, *pairs]) + " |")
        lines_tex.append(" & ".join([name, *pairs]) + " \\\\")
    lines_tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(lines_md) + "\n", "\n".join(lines_tex) + "\n"


CALIBRATION_COLUMNS = (("nll", "NLL"), ("cov95", "Cov95"), ("sharp_pos", "Sharp"))


def calibration_table(_metrics):
    """Per dataset: median innovation NLL (lowest bold), 95% coverage (closest to
    0.95 bold) and position sharpness sqrt(S_xx+S_yy)/box diagonal in % (not bolded:
    tighter is only better when coverage holds)."""
    from analyze_calibration import CALIBRATION_METHODS, OUT_DIR
    path = OUT_DIR / "calibration.csv"
    if not path.exists():
        return "### Calibration\n\n(calibration.csv missing; run analyze_calibration.py)\n", ""
    with path.open(encoding="utf-8") as f:
        data = {(row["method"], row["dataset"]): row for row in csv.DictReader(f)}
    datasets = [d for d in DATASETS if any(key[1] == d for key in data)]
    header = ["Noise model"] + [f"{d} {label}" for d in datasets for _, label in CALIBRATION_COLUMNS]

    def number(method, dataset, field):
        row = data.get((method, dataset))
        return None if row is None or not row.get(field) else float(row[field])

    best = {}
    for d in datasets:
        nll = [v for m in CALIBRATION_METHODS if (v := number(m, d, "nll")) is not None]
        cov = [v for m in CALIBRATION_METHODS if (v := number(m, d, "cov95")) is not None]
        best[d, "nll"] = min(nll) if nll else None
        best[d, "cov95"] = min(cov, key=lambda v: abs(v - 0.95)) if cov else None

    def text(value, field):
        if value is None:
            return "-"
        if field == "nll":
            return f"{value:.1f}" if value < 1000 else f"{value:.1e}"
        if field == "sharp_pos":
            return f"{100 * value:.1f}"
        return f"{value:.2f}"

    md = ["### Innovation calibration on correctly associated val updates", "",
          "NLL: median Gaussian innovation NLL (lower is better). Cov95: share of NIS below the "
          "chi-square(4) 95% quantile (ideal 0.95). Sharp: median predicted position std as % of "
          "the box diagonal (tighter is better only at good coverage).", "",
          "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    tex = ["\\begin{table}[t]", "\\centering",
           "\\caption{Innovation calibration: median NLL, 95\\% coverage (ideal 0.95) and "
           "position sharpness (\\% of box diagonal)}",
           "\\label{tab:calibration}", "\\resizebox{\\linewidth}{!}{%",
           "\\begin{tabular}{l" + "c" * (len(header) - 1) + "}", "\\toprule",
           " & ".join(header) + " \\\\", "\\midrule"]
    for method, name in CALIBRATION_METHODS.items():
        cells_md, cells_tex = [], []
        for d in datasets:
            for field, _ in CALIBRATION_COLUMNS:
                value = number(method, d, field)
                cell = text(value, field)
                is_best = value is not None and best.get((d, field)) == value
                cells_md.append(f"**{cell}**" if is_best else cell)
                cells_tex.append(f"\\textbf{{{cell}}}" if is_best else cell)
        md.append("| " + " | ".join([name, *cells_md]) + " |")
        tex.append(" & ".join([name, *cells_tex]) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(md) + "\n", "\n".join(tex) + "\n"


CONSUMER_BASE_NAMES = {
    "method_3_paper_hybrid_q7_ocsort_r": "Learned hybrid (Q7)",
    "method_3_fixed_kf_calibrated_pooled": "Fixed KF (one Q, R fitted on all)",
}


def consumer_variant_name(suffix: str) -> str:
    if suffix == "":
        return "as is (max_age 30)"
    if suffix.startswith("_unc"):
        return f"delete when std > {int(suffix[4:]) / 100:g} box diagonals"
    if suffix.startswith("_boxfix"):
        return f"IoU on lost-track boxes enlarged by fixed {int(suffix[7:10]) / 100:g} box (no uncertainty)"
    if suffix.startswith("_boxexp"):
        return f"IoU on lost-track boxes enlarged by {suffix[7:].removesuffix('_lost')} std (cap 0.5 box)"
    return {"_lrassoc": "learned R in Mahalanobis cost",
            "_lrassoc_logdet": "learned R + log det S likelihood ranking"}[suffix]


def consumer_cells(base: str, method: str, dataset: str, metrics, rng) -> tuple[list[str], list[str]]:
    """(markdown, latex) cells for one dataset: per-sequence mean HOTA, paired HOTA
    difference vs the base [95% bootstrap CI] (* = Wilcoxon p < 0.05), per-sequence
    mean AssA and total IDSW."""
    sequences = per_sequence(method, dataset)
    if not sequences:
        return ["-"] * 4, ["-"] * 4
    hota = np.mean([s["HOTA"] for s in sequences.values()])
    assa = np.mean([s["AssA"] for s in sequences.values()])
    idsw = fmt(value(metrics, method, dataset, "IDSW"), "IDSW")
    delta_md = delta_tex = ""
    reference = per_sequence(base, dataset)
    common = sorted(set(sequences) & set(reference))
    if method != base and common:
        result = compare(np.array([sequences[s]["HOTA"] - reference[s]["HOTA"] for s in common]), rng)
        star = "*" if result["p_value"] is not None and result["p_value"] < 0.05 else ""
        interval = f"[{result['ci_low']:+.2f}, {result['ci_high']:+.2f}]"
        delta_md = f"{result['mean_diff']:+.2f}{star} {interval}"
        delta_tex = f"{result['mean_diff']:+.2f}{'$^{*}$' if star else ''} {{\\scriptsize {interval}}}"
    numbers = [f"{hota:.2f}", None, f"{assa:.2f}", idsw]
    return ([delta_md if n is None else n for n in numbers],
            [delta_tex if n is None else n for n in numbers])


def consumer_table(metrics):
    """Each uncertainty consumer vs its base model, as per-sequence means with
    the paired per-sequence HOTA difference to the base."""
    rng = np.random.default_rng(0)
    columns = ("HOTA", "dHOTA", "AssA", "IDSW")
    delta_md, delta_tex = "ΔHOTA [95% CI]", "$\\Delta$HOTA"
    header_md = ["Noise model", "Uncertainty use"] + [
        f"{d} {delta_md if c == 'dHOTA' else c}" for d in CONSUMER_DATASETS for c in columns]
    header_tex = ["Noise model", "Uncertainty use"] + [
        f"{d} {delta_tex if c == 'dHOTA' else c}" for d in CONSUMER_DATASETS for c in columns]
    md = ["### Using the predicted uncertainty in the tracker", "",
          "HOTA and AssA are means over the val sequences (each sequence weighted equally); "
          "IDSW is the total. ΔHOTA is the mean paired per-sequence difference to the same "
          "noise model without the consumer, with a 95% bootstrap CI over sequences; "
          "* = Wilcoxon signed-rank p < 0.05.", "",
          "| " + " | ".join(header_md) + " |", "|" + "---|" * len(header_md)]
    tex = ["\\begin{table}[t]", "\\centering",
           "\\caption{Tracker components that consume the predicted uncertainty. HOTA and AssA are "
           "per-sequence means, IDSW the total; $\\Delta$HOTA is the mean paired per-sequence "
           "difference to the same noise model without the consumer, with a 95\\% bootstrap CI; "
           "$^{*}$ Wilcoxon $p<0.05$.}",
           "\\label{tab:consumers}", "\\resizebox{\\linewidth}{!}{%",
           "\\begin{tabular}{ll" + "c" * (len(header_tex) - 2) + "}", "\\toprule",
           " & ".join(header_tex) + " \\\\", "\\midrule"]
    for base in CONSUMER_BASES:
        suffixes = [""] + [m[len(base):] for m in CONSUMER_METHODS if m.startswith(base + "_")]
        for suffix in suffixes:
            method = base + suffix
            cells_md, cells_tex = [], []
            for d in CONSUMER_DATASETS:
                dataset_md, dataset_tex = consumer_cells(base, method, d, metrics, rng)
                cells_md += dataset_md
                cells_tex += dataset_tex
            name = CONSUMER_BASE_NAMES[base] if suffix == "" else ""
            variant = consumer_variant_name(suffix)
            md.append("| " + " | ".join([name, variant, *cells_md]) + " |")
            tex.append(" & ".join([name, variant.replace(">", "$>$"), *cells_tex]) + " \\\\")
        tex.append("\\midrule")
    tex[-1] = "\\bottomrule"
    tex += ["\\end{tabular}}", "\\end{table}"]
    return "\n".join(md) + "\n", "\n".join(tex) + "\n"


def main() -> None:
    metrics = load_metrics()
    out_dir = RESULTS_ROOT / "tables"
    out_dir.mkdir(exist_ok=True)
    all_md = []
    for name, build in (("main", main_table), ("qr_ablation", ablation_table),
                        ("r_scale", r_scale_table), ("calibration", calibration_table),
                        ("consumers", consumer_table)):
        md, tex = build(metrics)
        (out_dir / f"{name}.md").write_text(md, encoding="utf-8")
        (out_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
        all_md.append(md)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # "Δ" on a cp1252 console
    print("\n".join(all_md))
    print(f"Tables written to {out_dir}")


if __name__ == "__main__":
    main()
