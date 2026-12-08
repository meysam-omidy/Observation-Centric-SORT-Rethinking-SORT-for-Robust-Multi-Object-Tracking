"""Build the paper tables from run_benchmark_matrix.py's benchmark_summary.csv.

Writes Markdown (for reading) and LaTeX booktabs (for the paper) versions of
  1. main:        noise models x datasets (HOTA, AssA, IDF1, IDSW), valid fixed R throughout
  2. ablation:    Q source x R source for hybrid_q7 (HOTA per dataset + mean)
  3. r_scale:     each learned model unscaled vs with R scaled by R_SCALE
  4. calibration: innovation NLL, 95% coverage and sharpness per dataset, from
                  analyze_calibration.py's calibration.csv
  5. consumers:   uncertainty consumers vs their base model (per-sequence means)
  6. test:        evaluation-server scores from test_results/ (see load_test_scores)
into <RESULTS_ROOT>/tables/.  Missing runs are shown as "-", so the script can
be rerun while the matrix is still filling in.  Best value per column is bold.
"""

from __future__ import annotations

import csv
import json
import sys
import zipfile

import numpy as np

from significance_tests import compare, per_sequence
from run_benchmark_matrix import (CONSUMER_BASES, CONSUMER_DATASETS, CONSUMER_METHODS, DATASETS,
                                  DETECTORS, METHOD_DATASETS, R_SCALE, RESULTS_ROOT, ROOT,
                                  TRANSFER_DETECTORS, TRANSFER_METHODS)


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


def load_metrics(detector: str = DETECTORS[0]) -> dict[tuple[str, str], dict[str, str]]:
    """(method, dataset) -> summary row, for one detector (default: the main one)."""
    path = RESULTS_ROOT / "benchmark_summary.csv"
    with path.open(encoding="utf-8") as f:
        return {
            (row["method"], row["dataset"]): row
            for row in csv.DictReader(f)
            if row["exit_code"] == "0" and row["HOTA"] and row["detector"] == detector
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
    if metric.startswith("test_"):   # servers report one decimal
        return f"{number:.1f}"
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


TEST_RESULTS_DIR = ROOT / "test_results"
TEST_ROWS = {
    "method_3_fixed_kf_ocsort_r": "Fixed KF (OC-SORT Q, R)",
    "method_3_fixed_kf_calibrated_pooled": "Fixed KF (one Q, R fitted on all datasets)",
    "method_3_fixed_kf_calibrated_pooled_boxexp1_lost": "  + lost-track IoU boxes enlarged by 1 std",
    "method_3_paper_hybrid_q7_ocsort_r": "Learned hybrid (Q7)",
    "method_3_paper_hybrid_q7_ocsort_r_boxexp1_lost": "  + lost-track IoU boxes enlarged by 1 std",
}
TEST_METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA")
# Published OC-SORT test results (own YOLOX-X detector, interpolated); check against the paper.
PUBLISHED_OCSORT = {
    "MOT17": {"HOTA": 63.2},
    "MOT20": {"HOTA": 62.1},
    "DanceTrack": {"HOTA": 55.1, "DetA": 80.3, "AssA": 38.3, "IDF1": 54.6, "MOTA": 92.0},
}


def load_test_scores() -> dict[tuple[str, str], dict[str, float]]:
    """(method, dataset) -> server scores, from test_results/<method>_<dataset>_<detector>.zip
    (the CodaLab result zip holding scores.json) or a hand-written .json with the same name
    and keys (for servers that only show the scores on a web page, e.g. MOTChallenge)."""
    scores, seen = {}, {}
    if not TEST_RESULTS_DIR.is_dir():
        return scores
    for path in sorted(TEST_RESULTS_DIR.iterdir()):
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                if "scores.json" in names:           # DanceTrack CodaLab
                    raw = archive.read("scores.json")
                    data = json.loads(raw)
                elif "scores.txt" in names:          # SportsMOT CodaLab: "KEY: value" lines
                    raw = archive.read("scores.txt")
                    data = dict(line.split(":", 1) for line in raw.decode().splitlines() if ":" in line)
                else:
                    continue
                # Two downloads of the same server result are byte-identical, including the
                # server's elapsed time; flag them, since distinct runs never match exactly.
                key = raw + archive.read("metadata") if "metadata" in names else None
                if key is not None and key in seen:
                    print(f"WARNING: {path.name} has the same server result as {seen[key]} "
                          "(same scores and elapsed time): probably the wrong result downloaded",
                          file=sys.stderr)
                if key is not None:
                    seen.setdefault(key, path.name)
        elif path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            continue
        for dataset in DATASETS:
            marker = f"_{dataset.lower()}_"
            if marker in path.stem:
                method = path.stem.split(marker)[0]
                scores[(method, dataset)] = {k.strip(): float(v) for k, v in data.items()}
    return scores


def test_table(_metrics):
    scores = load_test_scores()
    datasets = [d for d in DATASETS if any(dataset == d for _, dataset in scores)]
    if not datasets:
        return "### Test split\n\nNo test results in test_results/ yet.\n", "% no test results yet\n"
    # Only the metrics a server reported for at least one of our rows (MOTChallenge: HOTA only).
    columns = [(d, m) for d in datasets for m in TEST_METRICS
               if any(m in s for (_, dataset), s in scores.items() if dataset == d)]
    header = ["Method"] + [f"{d} {m}" for d, m in columns] + ["Mean HOTA"]
    column_metrics = [f"test_{m}" for _, m in columns] + ["test_HOTA"]

    def with_mean(source) -> list[float | None]:
        hota = [source.get(d, {}).get("HOTA") for d in datasets]
        return [source.get(d, {}).get(m) for d, m in columns] + [mean(hota)]

    names, rows = [], []
    if any(d in PUBLISHED_OCSORT for d in datasets):
        names.append("OC-SORT (published)")
        rows.append(with_mean(PUBLISHED_OCSORT))
    for method, name in TEST_ROWS.items():
        row = with_mean({d: scores.get((method, d), {}) for d in datasets})
        if any(v is not None for v in row):
            names.append(name)
            rows.append(row)
    note = ("Scores returned by the evaluation servers (combined over all test sequences); "
            "MOTChallenge reports only HOTA for these submissions. Mean HOTA is the unweighted "
            "mean over the datasets. All our rows use the same YOLOX-X fine-tuned detections and "
            "OC-SORT's linear interpolation of gaps < 20 frames; settings were fixed on val "
            "before submission. OC-SORT (published) uses its own detectors.")
    return render("Test split results", "tab:test", header, names, rows, column_metrics,
                  note_md=note, note_tex=note.replace("<", "$<$"))


TRANSFER_NAMES = {
    "method_3_fixed_kf_ocsort_r": "Fixed KF (OC-SORT Q, R)",
    "method_3_fixed_kf_calibrated_pooled": "Fixed KF (one Q, R fitted on all datasets)",
    "method_3_paper_hybrid_q7_ocsort_r": "Learned hybrid (Q7)",
    "method_3_paper_hybrid_q7_ocsort_r_boxexp1_lost": "  + lost-track IoU boxes enlarged by 1 std",
}
TRANSFER_HYBRID = "method_3_paper_hybrid_q7_ocsort_r"
TRANSFER_CONSTANTS = ("method_3_fixed_kf_ocsort_r", "method_3_fixed_kf_calibrated_pooled")


def transfer_table(_metrics):
    """Detector transfer on val: combined HOTA per detector x dataset, then the hybrid's
    paired per-sequence HOTA difference to each constant over all val sequences."""
    detectors = (DETECTORS[0], *TRANSFER_DETECTORS)
    by_detector = {d: load_metrics(d) for d in detectors}
    header = ["Noise model"] + [f"{det} {ds}" for det in detectors for ds in DATASETS] + \
             [f"{det} mean" for det in detectors]
    column_metrics = ["HOTA"] * (len(header) - 1)
    rows = []
    for method in TRANSFER_METHODS:
        values = {det: [value(by_detector[det], method, ds, "HOTA")
                        if ds in METHOD_DATASETS.get(method, DATASETS) else None for ds in DATASETS]
                  for det in detectors}
        rows.append([v for det in detectors for v in values[det]] +
                    [mean(values[det]) for det in detectors])
    note = ("Val split, combined HOTA. The held-out detectors were seen neither by the learned "
            "model nor by the fitted constants (both fitted with YOLOX-X detections and used "
            "unchanged); detection thresholds are identical for all rows. The enlargement is "
            "evaluated on DanceTrack and SportsMOT only.")
    md, tex = render("Transfer to detectors unseen in training", "tab:transfer", header,
                     list(TRANSFER_NAMES.values()), rows, column_metrics, note_md=note, note_tex=note)

    rng = np.random.default_rng(0)
    paired_md = ["", "Learned hybrid minus each constant, per val sequence over all four datasets "
                 "(mean [95% bootstrap CI], Wilcoxon p, n sequences):", "",
                 "| Detector | vs " + " | vs ".join(TRANSFER_NAMES[c] for c in TRANSFER_CONSTANTS) + " |",
                 "|---|" + "---|" * len(TRANSFER_CONSTANTS)]
    for det in detectors:
        cells = []
        for constant in TRANSFER_CONSTANTS:
            diffs = []
            for ds in DATASETS:
                hybrid, reference = per_sequence(TRANSFER_HYBRID, ds, det), per_sequence(constant, ds, det)
                diffs += [hybrid[s]["HOTA"] - reference[s]["HOTA"] for s in sorted(set(hybrid) & set(reference))]
            if not diffs:
                cells.append("-")
                continue
            r = compare(np.array(diffs), rng)
            p = "-" if r["p_value"] is None else f"{r['p_value']:.3f}"
            cells.append(f"{r['mean_diff']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}], "
                         f"p={p}, n={len(diffs)}")
        paired_md.append(f"| {det} | " + " | ".join(cells) + " |")
    return md + "\n".join(paired_md) + "\n", tex


# ---------------------------------------------------------------------------
# Paper tables (SPL).  The paper's pipeline drops the learned association scorer
# ("_noassoc"); the tables above are the supplementary material.
# ---------------------------------------------------------------------------
PAPER_DETECTORS = (DETECTORS[0], *TRANSFER_DETECTORS)
PAPER_CALIBRATION_ROWS = {
    "method_3_fixed_kf_ocsort_r": "OC-SORT constant",
    "method_3_fixed_kf_calibrated": "Constant fitted per dataset",
    "method_3_fixed_kf_calibrated_pooled": "Constant fitted on all",
    "method_3_paper_hybrid_q7_ocsort_r": "Learned (ours)",
}
PAPER_LEARNED = "method_3_paper_hybrid_q7_ocsort_r"
PAPER_TRACKING_ROWS = {
    "method_3_fixed_kf_ocsort_r_noassoc": "OC-SORT constant",
    "method_3_fixed_kf_calibrated_pooled_noassoc": "Constant fitted on all",
    "method_3_paper_hybrid_q7_ocsort_r_noassoc": "Learned (ours)",
    "method_3_paper_hybrid_q7_ocsort_r_boxexp1_lost_noassoc": "  + lost-box enlargement",
}
PAPER_CONSUMER_ROWS = {   # base -> [(suffix, label)]; method = base + suffix + "_noassoc"
    "method_3_paper_hybrid_q7_ocsort_r": [
        ("", "as is"),
        ("_boxexp1_lost", "lost boxes enlarged by 1 std"),
        ("_boxfix025_lost", "lost boxes enlarged by fixed 0.25 box"),
        ("_boxfix050_lost", "lost boxes enlarged by fixed 0.5 box"),
        ("_unc050", "delete lost track at std > 0.5 diag."),
    ],
    "method_3_fixed_kf_calibrated_pooled": [
        ("", "as is"),
        ("_boxexp1_lost", "lost boxes enlarged by 1 std"),
        ("_unc050", "delete lost track at std > 0.5 diag."),
    ],
}


def render_text(title: str, label: str, header: list[str], rows: list[list[str]],
                note: str, wide: bool = True, tex_header: list[str] | None = None) -> tuple[str, str]:
    """Markdown + LaTeX for preformatted cells; "**x**" marks bold, " " indentation."""
    md = [f"### {title}", "", note, "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(row) + " |" for row in rows]

    def tex_cell(cell: str) -> str:
        cell = cell.replace(" ", "\\ ").replace("%", "\\%").replace(">", "$>$").replace("<", "$<$")
        cell = cell.replace("±", "$\\pm$").replace("Δ", "$\\Delta$")
        if cell.startswith("**") and cell.endswith("**"):
            cell = f"\\textbf{{{cell[2:-2]}}}"
        return cell.replace("*", "$^{*}$")

    env = "table*" if wide else "table"
    tex = [f"\\begin{{{env}}}[t]", "\\centering", f"\\caption{{{title}. {tex_cell(note)}}}",
           f"\\label{{{label}}}", "\\resizebox{\\linewidth}{!}{%",
           "\\begin{tabular}{l" + "c" * (len(header) - 1) + "}", "\\toprule",
           " & ".join(tex_cell(h) for h in (tex_header or header)) + " \\\\", "\\midrule"]
    tex += [" & ".join(tex_cell(c) for c in row) + " \\\\" for row in rows]
    tex += ["\\bottomrule", "\\end{tabular}}", f"\\end{{{env}}}"]
    return "\n".join(md) + "\n", "\n".join(tex) + "\n"


def bold_extreme(values: list[float | None], texts: list[str], lowest: bool) -> list[str]:
    present = [v for v in values if v is not None]
    if not present:
        return texts
    target = min(present) if lowest else max(present)
    return [f"**{t}**" if v is not None and v == target else t for v, t in zip(values, texts)]


def paper_calibration_table(_metrics):
    """Table 1: calibration per detector, as means over the four datasets, plus the
    learned model's paired per-sequence wins over each constant (ECE / NLL)."""
    from analyze_calibration import OUT_DIR as CALIBRATION_DIR

    def read(path):
        if not path.exists():
            return []
        with path.open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    columns = (("ece", "ECE"), ("nll", "NLL"), ("cov95", "Cov95"), ("sharp_pos", "Std %"))
    header = ["Noise model"] + [f"{det} {label}" for det in PAPER_DETECTORS for _, label in columns] + \
             [f"{det} learned better (ECE / NLL)" for det in PAPER_DETECTORS]
    cells = {method: [] for method in PAPER_CALIBRATION_ROWS}
    wins = {method: [] for method in PAPER_CALIBRATION_ROWS}
    for det in PAPER_DETECTORS:
        directory = CALIBRATION_DIR if det == DETECTORS[0] else CALIBRATION_DIR / det.lower()
        data = {(r["method"], r["dataset"]): r for r in read(directory / "calibration.csv")}
        paired = {(r["baseline"], r["metric"]): r for r in read(directory / "calibration_paired.csv")
                  if r["dataset"] == "All"}
        for field, _ in columns:
            values = []
            for method in PAPER_CALIBRATION_ROWS:
                per_dataset = [float(data[(method, d)][field]) for d in DATASETS if (method, d) in data]
                values.append(float(np.mean(per_dataset)) if len(per_dataset) == len(DATASETS) else None)
            if field == "nll":
                texts = ["-" if v is None else (">1000" if v >= 1000 else f"{v:.1f}") for v in values]
                texts = bold_extreme(values, texts, lowest=True)
            elif field == "ece":
                texts = bold_extreme(values, ["-" if v is None else f"{v:.3f}" for v in values], lowest=True)
            elif field == "cov95":
                texts = ["-" if v is None else f"{v:.2f}" for v in values]
            else:
                texts = ["-" if v is None else f"{100 * v:.1f}" for v in values]
            for method, text in zip(PAPER_CALIBRATION_ROWS, texts):
                cells[method].append(text)
        for method in PAPER_CALIBRATION_ROWS:
            if method == PAPER_LEARNED:
                wins[method].append("")
                continue
            parts = []
            for metric in ("ece", "nll"):
                r = paired.get((method, metric))
                if r is None:
                    parts.append("-")
                    continue
                star = "*" if r["p_value"] and float(r["p_value"]) < 0.05 else ""
                parts.append(f"{r['wins']}/{r['n']}{star}")
            wins[method].append(" / ".join(parts))
    rows = [[name, *cells[m], *wins[m]] for m, name in PAPER_CALIBRATION_ROWS.items()]
    note = ("Innovation calibration on the val split, on the correctly associated Kalman updates common "
            "to all compared models; each value is the mean over MOT17, MOT20, DanceTrack and SportsMOT. "
            "ECE: mean |coverage - nominal| over the 10-90% chi-square(4) levels; NLL: median Gaussian "
            "innovation NLL; Cov95: share inside the 95% region (ideal 0.95); Std %: median predicted "
            "position std in % of the box diagonal. Every noise model was fitted or trained with "
            f"{DETECTORS[0]} detections; {' and '.join(TRANSFER_DETECTORS)} are unseen. Learned better: "
            "val sequences (of all four datasets) on which the learned model has the lower ECE / NLL; "
            "* Wilcoxon signed-rank p < 0.05.")
    return render_text("Calibration of the Kalman innovations", "tab:paper_calibration", header, rows, note)


def paper_tracking_table(_metrics):
    """Table 2: tracking HOTA without the association scorer: val (combined) and test
    per dataset, plus the val mean with the unseen detectors."""
    by_detector = {det: load_metrics(det) for det in PAPER_DETECTORS}
    scores = load_test_scores()
    header = (["Noise model"] + [f"Val {d}" for d in DATASETS] + ["Val mean"]
              + [f"Test {d}" for d in DATASETS] + ["Test mean"]
              + [f"{det} val mean" for det in TRANSFER_DETECTORS])
    names = ["OC-SORT (published)"] + list(PAPER_TRACKING_ROWS.values())
    numeric = [[None] * (len(DATASETS) + 1)
               + [PUBLISHED_OCSORT.get(d, {}).get("HOTA") for d in DATASETS] + [None]
               + [None] * len(TRANSFER_DETECTORS)]
    for method in PAPER_TRACKING_ROWS:
        val = [value(by_detector[DETECTORS[0]], method, d, "HOTA") for d in DATASETS]
        test = [scores.get((method, d), {}).get("HOTA") for d in DATASETS]
        transfer = [mean([value(by_detector[det], method, d, "HOTA") for d in DATASETS])
                    for det in TRANSFER_DETECTORS]
        numeric.append([*val, mean(val), *test, mean(test), *transfer])
    kinds = ["val"] * (len(DATASETS) + 1) + ["test"] * (len(DATASETS) + 1) + ["val"] * len(TRANSFER_DETECTORS)
    columns = []
    for c, kind in enumerate(kinds):
        values = [row[c] for row in numeric[1:]]           # ours only; published is a reference
        texts = ["-" if v is None else (f"{v:.1f}" if kind == "test" and v == round(v, 1) else f"{v:.2f}")
                 for v in values]
        columns.append(bold_extreme(values, texts, lowest=False))
    published = ["-" if v is None else f"{v:.1f}" for v in numeric[0]]
    rows = [[names[0], *published]] + [[name, *(col[i] for col in columns)]
                                       for i, name in enumerate(names[1:])]

    rng = np.random.default_rng(0)
    learned = "method_3_paper_hybrid_q7_ocsort_r_noassoc"
    paired = []
    for constant in list(PAPER_TRACKING_ROWS)[:2]:
        diffs = []
        for d in DATASETS:
            a, b = per_sequence(learned, d), per_sequence(constant, d)
            diffs += [a[s]["HOTA"] - b[s]["HOTA"] for s in sorted(set(a) & set(b))]
        if diffs:
            r = compare(np.array(diffs), rng)
            paired.append(f"{r['mean_diff']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] vs the "
                          f"{PAPER_TRACKING_ROWS[constant].replace('Constant', 'constant')} (Wilcoxon p = {r['p_value']:.3f}, "
                          f"{r['wins']}/{r['n']} sequences better)")
    note = ("HOTA with plain OC-SORT association (no learned association scorer). Val: combined over the "
            f"val sequences, {DETECTORS[0]} detections; test: evaluation servers, linear interpolation of "
            "gaps < 20 frames, settings fixed on val. Lost-box enlargement only on DanceTrack and SportsMOT. "
            f"Last columns: val mean over the four datasets with the unseen {' and '.join(TRANSFER_DETECTORS)}. "
            "Paired per-sequence val HOTA of the learned model: " + "; ".join(paired) + ". "
            "OC-SORT (published) uses its own detections.")
    return render_text("Tracking accuracy (HOTA)", "tab:paper_tracking", header, rows, note)


def paper_consumer_table(_metrics):
    """Table 3: uncertainty consumers and their controls, without the scorer."""
    rng = np.random.default_rng(0)
    header = ["Noise model", "Use of the uncertainty"] + \
             [f"{d} {c}" for d in CONSUMER_DATASETS for c in ("HOTA", "ΔHOTA [95% CI]")]
    rows = []
    for base, variants in PAPER_CONSUMER_ROWS.items():
        reference = f"{base}_noassoc"
        for suffix, label in variants:
            method = f"{base}{suffix}_noassoc"
            cells = []
            for d in CONSUMER_DATASETS:
                md_cells, _ = consumer_cells(reference, method, d, {}, rng)
                cells += [md_cells[0], md_cells[1] or ""]
            name = PAPER_CALIBRATION_ROWS[base] if suffix == "" else ""
            rows.append([name, label, *cells])
    note = ("Val split, plain OC-SORT association. HOTA: mean over sequences; ΔHOTA: mean paired "
            "per-sequence difference to the same noise model as is, 95% bootstrap CI, * Wilcoxon p < 0.05. "
            "Enlargement: IoU of lost tracks (missed >= 1 frame) against a predicted box grown by k predicted "
            "std per side, capped at 0.5 box; the fixed rows grow it by a constant fraction of the box instead.")
    return render_text("Using the predicted uncertainty in the tracker", "tab:paper_consumers",
                       header, rows, note.replace(">=", "≥"))


def main() -> None:
    metrics = load_metrics()
    out_dir = RESULTS_ROOT / "tables"
    out_dir.mkdir(exist_ok=True)
    all_md = []
    for name, build in (("paper_1_calibration", paper_calibration_table),
                        ("paper_2_tracking", paper_tracking_table),
                        ("paper_3_consumers", paper_consumer_table),
                        ("main", main_table), ("qr_ablation", ablation_table),
                        ("r_scale", r_scale_table), ("calibration", calibration_table),
                        ("consumers", consumer_table), ("test", test_table),
                        ("transfer", transfer_table)):
        md, tex = build(metrics)
        (out_dir / f"{name}.md").write_text(md, encoding="utf-8")
        (out_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
        all_md.append(md)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # "Δ" on a cp1252 console
    print("\n".join(all_md))
    print(f"Tables written to {out_dir}")


if __name__ == "__main__":
    main()
