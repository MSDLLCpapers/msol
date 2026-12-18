"""Export the actual shared J0/J1 masks from 25 trusted, digest-pinned states.

This reads saved preprocessing metadata only: no fit, transform, model loading,
prediction, or descriptor reselection. Never use an untrusted pickle audit.
"""

import argparse
import csv
import io
import json
import pickle
import re
from pathlib import Path

import numpy as np

from msol.paper_workflow.provenance import sha256_file

DEFAULT_AUDIT = Path(
    "data/08_reporting/paper_readiness/maxpartialcharge_fold_audit_20261117/audit.json"
)
DEFAULT_OUTPUT = Path("paper/latex/tables")
EXPECTED_CELLS = {(seed, fold) for seed in range(100, 501, 100) for fold in range(5)}
PREFIXES = {
    "solute": "solute_descriptors__smilescachetransformer__",
    "solvent": "solvent_descriptors__mixture__",
}
FEATURE_PATTERN = re.compile(r"f(\d+)")
CSV_COLUMNS = [
    "seed",
    "fold",
    "kind",
    "model_feature",
    "original_descriptor_index",
    "descriptor_name",
    "original_feature_name",
]


def latex_name(value):
    """Escape identifiers, allowing line wrapping after every literal underscore."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_\allowbreak{}",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(value))


def extract_cell(record):
    """Resolve fN only after the saved imputer's all-missing-column removal."""
    path = Path(record["state_path"])
    # The digest is checked immediately before deserialization of owned inputs.
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Audited state digest mismatch: {path}")
    with path.open("rb") as handle:
        state = pickle.load(handle)
    if (
        state["descriptor_corr_threshold"] != 0.15
        or record["descriptor_corr_threshold"] != 0.15
        or state["use_j2"]
        or set(state["_predictor_targets"]) != {"J0", "J1"}
    ):
        raise ValueError(f"Unexpected interaction-head/selection configuration: {path}")
    steps = state["_pipeline"].named_steps
    names = np.asarray(steps["descriptors"].get_feature_names_out(), dtype=str)
    statistics = np.asarray(steps["impute"].statistics_, dtype=float)
    if names.ndim != 1 or names.shape != statistics.shape:
        raise ValueError(f"Descriptor/imputer identity mismatch: {path}")
    if steps["impute"].get_params().get("keep_empty_features", False):
        raise ValueError(f"Unexpected all-missing-column retention: {path}")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate original descriptor identities: {path}")
    available_indices = np.flatnonzero(~np.isnan(statistics))
    kept = state["_kept_columns"]
    if not isinstance(kept, list) or not kept or len(set(kept)) != len(kept):
        raise ValueError(f"Missing or ambiguous saved feature mask: {path}")
    features = []
    for column in kept:
        match = FEATURE_PATTERN.fullmatch(column)
        feature = {"model_feature": column}
        if match:
            index = int(match.group(1))
            if index >= len(available_indices):
                raise ValueError(f"Saved fN exceeds imputed descriptor width: {path}")
            original_index = int(available_indices[index])
            original = str(names[original_index])
            kinds = [
                kind for kind, prefix in PREFIXES.items() if original.startswith(prefix)
            ]
            if len(kinds) != 1:
                raise ValueError(f"Unrecognized RDKit descriptor identity: {original}")
            kind = kinds[0]
            feature.update(
                kind=kind,
                original_descriptor_index=original_index,
                descriptor_name=original.removeprefix(PREFIXES[kind]),
                original_feature_name=original,
            )
        else:
            feature.update(
                kind="other",
                original_descriptor_index=None,
                descriptor_name=None,
                original_feature_name=column,
            )
        features.append(feature)
    counts = {
        kind: sum(f["kind"] == kind for f in features) for kind in (*PREFIXES, "other")
    }
    return {
        "seed": record["seed"],
        "fold": record["fold"],
        "state_path": str(path),
        "state_sha256": record["sha256"],
        "descriptor_corr_threshold": state["descriptor_corr_threshold"],
        "shared_heads": list(state["_predictor_targets"]),
        "n_original_descriptors": len(names),
        "n_post_imputation_descriptors": len(available_indices),
        "all_missing_descriptors_removed": names[np.isnan(statistics)].tolist(),
        "counts": counts,
        "features": features,
    }


def render_latex(cells):
    """Split long lists into small rows so longtable can break inside each cell."""
    header = r"Seed & Fold & Retained solute RDKit descriptors & Retained solvent RDKit descriptors \\"
    lines = [
        "% Generated by paper/figures/retained_descriptor_table.py; do not edit rows manually.",
        r"\begingroup",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\begin{longtable}{@{}p{0.06\textwidth}p{0.05\textwidth}>{\raggedright\arraybackslash}p{0.40\textwidth}>{\raggedright\arraybackslash}p{0.40\textwidth}@{}}",
        r"\caption{Complete retained RDKit descriptor lists for all 25 accepted MSol seed/fold cells. Folds are zero-based. Each saved mask is shared by the $J_0$ and $J_1$ regressors. Names are complete RDKit names with the role-specific pipeline prefixes defined in the text omitted. Repeated seed/fold rows continue the same list, in saved feature order; a dash means no further entries in that column.}\label{tab:retained-msol-descriptors}\\",
        r"\toprule",
        header,
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{4}{l}{\tablename\ \thetable\ (continued)}\\",
        r"\toprule",
        header,
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{4}{r}{Continued on next page}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for cell in cells:
        lists = {
            kind: [f["descriptor_name"] for f in cell["features"] if f["kind"] == kind]
            for kind in PREFIXES
        }
        # At most six names per column per row: no unbreakable fold-sized rows.
        for start in range(0, max(1, *(len(names) for names in lists.values())), 6):
            columns = [
                "; ".join(latex_name(name) for name in names[start : start + 6])
                or "---"
                for names in lists.values()
            ]
            lines.append(
                f"{cell['seed']} & {cell['fold']} & {columns[0]} & {columns[1]} "
                + r"\\"
            )
        lines.append(r"\addlinespace[3pt]")
    lines.extend([r"\end{longtable}", r"\endgroup", ""])
    return "\n".join(lines)


def export_tables(audit_path, output_dir):
    audit = json.loads(audit_path.read_text())
    records = audit["models"]
    identities = [(record["seed"], record["fold"]) for record in records]
    if len(identities) != 25 or set(identities) != EXPECTED_CELLS:
        raise ValueError("Audit must contain exactly seeds 100--500 by 100, folds 0--4")
    manifest_path = Path(audit["manifest"])
    if sha256_file(manifest_path) != audit["manifest_sha256"]:
        raise ValueError("Accepted publication manifest differs from the audit")
    cells = [
        extract_cell(record)
        for record in sorted(records, key=lambda r: (r["seed"], r["fold"]))
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for cell in cells:
        for feature in cell["features"]:
            writer.writerow({"seed": cell["seed"], "fold": cell["fold"], **feature})
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "retained_msol_descriptors.csv"
    tex_path = output_dir / "retained_msol_descriptors.tex"
    csv_path.write_text(buffer.getvalue())
    tex_path.write_text(render_latex(cells))
    summary = {
        "n_cells": len(cells),
        "retained_occurrences": {
            kind: sum(cell["counts"][kind] for cell in cells)
            for kind in (*PREFIXES, "other")
        },
        "distinct_original_features": {
            kind: len(
                {
                    f["original_feature_name"]
                    for c in cells
                    for f in c["features"]
                    if f["kind"] == kind
                }
            )
            for kind in (*PREFIXES, "other")
        },
        "other_retained_inputs": sorted(
            {
                f["original_feature_name"]
                for c in cells
                for f in c["features"]
                if f["kind"] == "other"
            }
        ),
        "total_all_missing_descriptor_occurrences_removed": sum(
            len(c["all_missing_descriptors_removed"]) for c in cells
        ),
    }
    evidence = {
        "audit": {"path": str(audit_path), "sha256": sha256_file(audit_path)},
        "manifest": {"path": str(manifest_path), "sha256": audit["manifest_sha256"]},
        "generator": {
            "path": str(Path(__file__).relative_to(Path.cwd())),
            "sha256": sha256_file(Path(__file__)),
        },
        "selection_implementation": {
            "path": "src/msol/models/msol.py",
            "sha256": sha256_file("src/msol/models/msol.py"),
        },
        "selection_rule": "Train-only max(abs(Spearman(descriptor, J0)), abs(Spearman(descriptor, J1))) >= 0.15; constant descriptors dropped; non-fN covariates always retained.",
        "identity_rule": "Drop original descriptor names where saved impute.statistics_ is NaN, then map fN to position N. original_descriptor_index is zero-based before imputation.",
        "descriptor_prefixes": PREFIXES,
        "shared_J0_J1_mask": True,
        "no_training_or_inference": True,
        "summary": summary,
        "cells": cells,
        "outputs": {str(path): sha256_file(path) for path in (csv_path, tex_path)},
    }
    (output_dir / "retained_msol_descriptors.json").write_text(
        json.dumps(evidence, indent=2) + "\n"
    )
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    evidence = export_tables(args.audit, args.output_dir)
    print(json.dumps(evidence["summary"], indent=2))
    print("seed fold solute solvent other")
    for cell in evidence["cells"]:
        print(
            cell["seed"],
            cell["fold"],
            *(cell["counts"][kind] for kind in (*PREFIXES, "other")),
        )


if __name__ == "__main__":
    main()
