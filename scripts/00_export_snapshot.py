"""Rebuild the benchmark snapshot from vendored raw source data.

The preprocessing in :mod:`msol.preprocess` builds
``data/05_model_input/benchmark_snapshot.csv`` from raw datasets supplied in
``data/01_raw``.

Four public sources (``allen``, ``bigsol_v2_clean``, ``mixture_sol_db``, ``etc``)
are built from raw.

Run from the repo root:
    uv run python scripts/00_export_snapshot.py             # 4 public sources + figure
    uv run python scripts/00_export_snapshot.py --no-figure # skip the waterfall figure
    uv run python scripts/00_export_snapshot.py --figure-only  # figure, no CSV write

The snapshot is always built with per-stage count tracking; a "kept vs discarded"
preprocessing waterfall is rendered under ``data/08_reporting/preprocessing_sankey/``
(see :func:`msol.preprocess.build_stages` and
:func:`msol.plots.plot_preprocessing_sankey`), and pass ``--no-figure`` to skip it.
A full build also persists the data-intake cascade trace next to the snapshot CSV
(``benchmark_snapshot.intake.json``), so ``--figure-only`` reproduces the figure by
reading the snapshot CSV + that JSON -- no raw data or rebuild required.

Analysis-only exports may override ``--min-binary-system-samples`` with a
separate output, never the default benchmark or an existing-source update.
Their intake sidecar binds the CSV and all raw inputs by SHA256.
"""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
from uuid import uuid4

import pandas as pd

from msol.constants import (
    RAW_DATA_DIR,
    REPORTING_DIR,
    SHAPE_TEMPERATURE_RANGE_K,
    SNAPSHOT_PATH,
    TEMPERATURE,
)
from msol.plots import plot_preprocessing_sankey
from msol.preprocess import (
    PUBLIC_SOURCES,
    build_snapshot,
    build_stages,
    replace_snapshot_sources,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

DEFAULT_FIGURE_PATH = (
    REPORTING_DIR / "preprocessing_sankey" / "preprocessing_sankey.png"
)


def _intake_path(snapshot_path: Path) -> Path:
    """Sidecar JSON holding the data-intake cascade trace for a snapshot CSV."""
    return snapshot_path.with_suffix(".intake.json")


# Short human labels for the waterfall stages (stage name -> label).
LABEL_MAP = {
    "input": "Raw",
    "canonicalize_solute_smiles": "Valid solute SMILES",
    "exclude_solutes": "Exclude solutes",
    "exclude_solute_mixtures": "No solute mixtures",
    "mole_fraction_sum": "mol-frac sums to 1",
    "drop_null_first_solvent": "Has solvent 1",
    "remove_charged_species": "No charged species",
    "exclude_systems": "Exclude systems",
    "dropna_concentration": "Has concentration",
    "conc_range_mol_per_l": "mol/L range",
    "conc_range_g_per_l": "g/L range",
    "min_data_per_solute": "Min pts / solute",
    "min_binary_system_samples": "Min binary samples",
    "min_solvent_systems_per_solute": "Min systems / solute",
    "cap_fully_dissolved_fraction": "Cap fully-dissolved",
    "dedup": "Deduplicate",
    "source_filter": "Keep sources",
    "temperature_filter": "T = 0-120C",
    "binary_rows": "Binary systems (2 solvents)",
    "fittable_curve_rows": "Fittable (>=3 pts)",
    "fit_success_rows": "JA fit success",
    "clean_concave_rows": "JA clean (concave)",
    "shape_kept_rows": "Clean (shape filter)",
    "reversal_kept_rows": "Composition-consistent",
}


def _temperature_bound(value: str) -> float | None:
    """Parse one ``--temperature-range`` bound: a float, or 'null'/'none' -> None."""
    if value.lower() in ("null", "none"):
        return None
    return float(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="Override the source list (default: the 4 public sources).",
    )
    parser.add_argument(
        "--raw-dir",
        default=str(RAW_DATA_DIR),
        help=f"Directory holding the vendored raw data (default: {RAW_DATA_DIR}).",
    )
    parser.add_argument(
        "--update-existing",
        action="store_true",
        help="Replace only the explicitly requested sources in an existing snapshot.",
    )
    parser.add_argument(
        "--output",
        default=str(SNAPSHOT_PATH),
        help=f"Output CSV path (default: {SNAPSHOT_PATH}).",
    )
    parser.add_argument(
        "--min-binary-system-samples",
        type=int,
        default=None,
        help="Override the binary-row minimum for an isolated analysis snapshot.",
    )
    parser.add_argument(
        "--add-ja",
        action="store_true",
        help="Merge the Jouyban-Acree per-curve fits (off by default).",
    )
    parser.add_argument(
        "--no-figure",
        action="store_true",
        help="Skip rendering the preprocessing 'kept vs discarded' waterfall "
        "(rendered by default).",
    )
    parser.add_argument(
        "--figure-only",
        action="store_true",
        help="Reproduce the waterfall from the persisted snapshot CSV + intake JSON "
        "(no raw data, no rebuild). Requires an earlier full build.",
    )
    parser.add_argument(
        "--figure-path",
        default=str(DEFAULT_FIGURE_PATH),
        help=f"Output PNG path for the waterfall (default: {DEFAULT_FIGURE_PATH}).",
    )
    parser.add_argument(
        "--temperature-range",
        type=_temperature_bound,
        nargs=2,
        metavar=("LO_K", "HI_K"),
        default=None,
        help="Inclusive [LO_K, HI_K] snapshot temperature window (default the "
        f"0-120 degC band, {SHAPE_TEMPERATURE_RANGE_K}). Either bound may be 'null' "
        "to leave that side unbounded; 'null null' keeps all temperatures. For a "
        f"single-T build pass a tight band, e.g. '{TEMPERATURE - 1:g} "
        f"{TEMPERATURE + 1:g}'.",
    )
    parser.add_argument(
        "--concave-filter",
        action="store_true",
        help="Use the JA concave-fit funnel (binary -> fittable -> fit success -> "
        "concave) for the waterfall instead of the default fit-free 'above lower "
        "endpoint' shape criterion.",
    )
    parser.add_argument(
        "--no-curve-filter",
        action="store_true",
        help="Omit the binary-curve / JA-model filtering sub-funnel from the "
        "waterfall: show only the data-intake row cascade (dedup + temperature "
        "filter).",
    )
    return parser.parse_args()


def _resolve_figure_path(args: argparse.Namespace) -> Path:
    """Figure output path; non-shape variants get distinct default filenames."""
    figure_path = Path(args.figure_path)
    if figure_path == DEFAULT_FIGURE_PATH:
        if args.no_curve_filter:
            figure_path = figure_path.with_name(
                "preprocessing_sankey_no_curve_filter.png"
            )
        elif args.concave_filter:
            figure_path = figure_path.with_name("preprocessing_sankey_concave.png")
    return figure_path


def _render_figure(
    snapshot, intake: dict, curve_filter: str, figure_path: Path
) -> None:
    """Build the waterfall stages from a snapshot + intake trace and render them."""
    stages = build_stages(snapshot, intake, curve_filter=curve_filter)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    plot_preprocessing_sankey(stages, save_path=figure_path, label_map=LABEL_MAP)
    logger.info("Saved %s", figure_path)


def _write_source_update(
    snapshot_path: Path, intake_path: Path, snapshot: pd.DataFrame, intake: dict
) -> None:
    """Commit an updated snapshot and sidecar together, rolling back on failure."""
    old_csv = snapshot_path.read_bytes()
    old_sidecar = intake_path.read_bytes() if intake_path.exists() else None
    temp_csv = snapshot_path.with_name(f".{snapshot_path.name}.{uuid4().hex}.tmp")
    temp_sidecar = intake_path.with_name(f".{intake_path.name}.{uuid4().hex}.tmp")
    csv_replaced = False
    try:
        snapshot.to_csv(temp_csv, index=False)
        temp_sidecar.write_text(json.dumps(intake, indent=2))
        os.replace(temp_csv, snapshot_path)
        csv_replaced = True
        os.replace(temp_sidecar, intake_path)
    except Exception:
        if csv_replaced:
            snapshot_path.write_bytes(old_csv)
            if old_sidecar is None:
                intake_path.unlink(missing_ok=True)
            else:
                intake_path.write_bytes(old_sidecar)
        raise
    finally:
        temp_csv.unlink(missing_ok=True)
        temp_sidecar.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()

    if args.update_existing and args.figure_only:
        raise SystemExit("--update-existing cannot be combined with --figure-only.")
    # The waterfall's curve sub-funnel: the default is the fit-free "above lower
    # endpoint" shape criterion; --concave-filter switches to the JA concave-fit
    # funnel; --no-curve-filter omits the sub-funnel entirely.
    if args.no_curve_filter:
        curve_filter = "none"
    elif args.concave_filter:
        curve_filter = "concave"
    else:
        curve_filter = "shape"

    snapshot_path = Path(args.output)
    intake_path = _intake_path(snapshot_path)
    if args.min_binary_system_samples is not None:
        if args.min_binary_system_samples < 1:
            raise SystemExit("min_binary_system_samples must be >= 1")
        if args.update_existing or args.figure_only:
            raise SystemExit(
                "A threshold override cannot update or render an existing snapshot."
            )
        if snapshot_path.resolve() == SNAPSHOT_PATH.resolve():
            raise SystemExit(
                "A threshold override requires a non-benchmark output path."
            )

    # --figure-only reproduces a full-build waterfall from persisted inputs. A
    # source-update sidecar intentionally cannot be used as that full trace.
    if args.figure_only:
        if not (snapshot_path.exists() and intake_path.exists()):
            raise SystemExit(
                f"--figure-only needs an existing snapshot ({snapshot_path}) and its "
                f"intake trace ({intake_path}); run a full build first."
            )
        snapshot = pd.read_csv(snapshot_path, low_memory=False)
        intake = json.loads(intake_path.read_text())
        if intake.get("mode") == "source_update":
            raise SystemExit(
                "--figure-only requires a full-build intake trace, not a source-update "
                "sidecar."
            )
        _render_figure(snapshot, intake, curve_filter, _resolve_figure_path(args))
        return

    sources = args.sources
    if sources is None:
        if args.update_existing:
            raise SystemExit("--update-existing requires an explicit --sources list.")
        sources = list(PUBLIC_SOURCES)
    if args.update_existing and not snapshot_path.exists():
        raise SystemExit(
            f"--update-existing requires an existing snapshot at {snapshot_path}."
        )
    input_hashes = {}
    if args.min_binary_system_samples is not None:
        inputs = {p.resolve() for p in Path(args.raw_dir).rglob("*") if p.is_file()}
        outputs = {snapshot_path.resolve(), intake_path.resolve()}
        if not args.no_figure:
            outputs.add(_resolve_figure_path(args).resolve())
        if outputs & inputs or SNAPSHOT_PATH.resolve() in outputs:
            raise SystemExit(
                "Analysis outputs cannot overwrite the benchmark or a hashed input."
            )
        for path in sorted(inputs):
            with path.open("rb") as handle:
                input_hashes[
                    os.path.relpath(path, Path(__file__).resolve().parents[1])
                ] = hashlib.file_digest(handle, "sha256").hexdigest()

    # Temperature window. Default is the multi-temperature 0-120 degC band; either
    # bound may be 'null' (unbounded), so '--temperature-range null null' keeps all
    # temperatures and a tight band gives a single-T build.
    if args.temperature_range is not None:
        temperature_range = tuple(args.temperature_range)
    else:
        temperature_range = SHAPE_TEMPERATURE_RANGE_K

    df, intake = build_snapshot(
        sources=sources,
        raw_dir=args.raw_dir,
        temperature_range=temperature_range,
        add_ja=args.add_ja,
        min_binary_system_samples=args.min_binary_system_samples,
    )

    if args.update_existing:
        base = pd.read_csv(snapshot_path, low_memory=False)
        merged = replace_snapshot_sources(base, df, sources)
        selected = set(sources)
        preserved = base.loc[~base["source"].astype(str).isin(selected)].reset_index(
            drop=True
        )
        merged_preserved = merged.iloc[: len(preserved)].reset_index(drop=True)
        pd.testing.assert_frame_equal(preserved, merged_preserved)
        intake = {
            "mode": "source_update",
            "replaced_sources": sorted(selected),
            "source_intake": intake,
            "merged_source_counts": {
                str(source): int(count)
                for source, count in merged["source"].value_counts().items()
            },
        }
        _write_source_update(snapshot_path, intake_path, merged, intake)
        df = merged
        logger.info("Updated sources %s in %s", sorted(selected), snapshot_path)
    else:
        df.to_csv(snapshot_path, index=False)
        if args.min_binary_system_samples is not None:
            with snapshot_path.open("rb") as handle:
                snapshot_hash = hashlib.file_digest(handle, "sha256").hexdigest()
            intake.update(
                min_binary_system_samples=args.min_binary_system_samples,
                snapshot_sha256=snapshot_hash,
                input_sha256=input_hashes,
            )
        intake_path.write_text(json.dumps(intake, indent=2))

    binary = df[df["solvent_smiles_2"].notna()]
    logger.info("Wrote %d rows to %s", len(df), snapshot_path)
    logger.info("Wrote intake trace to %s", intake_path)
    logger.info(
        "Snapshot: %d total rows, %d binary rows, %d sources.",
        len(df),
        len(binary),
        df["source"].nunique(),
    )

    if not args.no_figure:
        if intake.get("mode") == "source_update":
            # A source-update sidecar only traces the replaced source(s), not the
            # full cascade build_stages needs; regenerate the figure via a full
            # build (no --update-existing) instead.
            logger.warning(
                "Skipping the preprocessing waterfall: --update-existing only "
                "traces the replaced source(s), not the full cascade. Run without "
                "--update-existing (or with --figure-only after a full build) to "
                "regenerate it."
            )
        else:
            _render_figure(df, intake, curve_filter, _resolve_figure_path(args))


if __name__ == "__main__":
    main()
