"""Frozen scientific preparation, shard execution and local report assembly.

Transport and scheduling belong to internal launchers; portable workers emit receipts.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from msol.paper_workflow.provenance import (
    csv_signature,
    load_manifest,
    object_hash,
    save_manifest,
    sha256_file,
)

from .manifest import (
    BINARY_SUPPORT,
    INPUT_NAMES,
    OBSERVATION_MODES,
    REVEAL_SEEDS,
    SUPPORT_SIZES,
    checked_file,
    contained_path,
    validate_figures,
    validate_interaction_transfer,
    verify_owner,
)


def source_files(repository=Path(".")):
    """Inventory the delivered source tree, including ordinary requirements."""
    repository = Path(repository).resolve()
    paths = {
        path.relative_to(repository).as_posix(): path
        for path in (repository / "src" / "msol").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }
    for name in (
        "05_few_shot_comparison.py",
        "06_endpoint_learning_curve.py",
        "paper.py",
    ):
        path = repository / "scripts" / name
        if not path.is_file():
            path = repository / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing delivered source: {path}")
        paths[name] = path
    for name in ("inference", "native"):
        relative = f"requirements/paper/{name}.txt"
        path = repository / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing delivered source: {path}")
        paths[relative] = path
    return {name: sha256_file(path) for name, path in sorted(paths.items())}


def _source_path(repository, name):
    path = Path(repository) / name
    if not path.is_file() and "/" not in name:
        path = Path(repository) / "scripts" / name
    return path


def verify_code(manifest, *, repository=None):
    settings = manifest["settings"]["mixture_learning"]
    if object_hash(settings["source_files"]) != settings["source_sha256"]:
        raise ValueError("Mixture source inventory signature mismatch")
    repository = (
        Path(__file__).resolve().parents[4]
        if repository is None
        else Path(repository).resolve()
    )
    for name, expected in settings["source_files"].items():
        checked_file(_source_path(repository, name), expected)


def _local_entry(path, remote, *, model_visible=True):
    path = Path(path).resolve()
    try:
        relative = path.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"Mixture local paths must be repository-relative: {path}"
        ) from exc
    return {
        **csv_signature(path),
        "path": str(remote),
        "local_path": relative,
        "model_visible": model_visible,
    }


def _write_table(run, remote_root, key, frame, *, model_visible=True):
    relative = Path("inputs") / (key + ".csv")
    path = contained_path(run, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = frame.copy()
    for column in ("f1", "mf1", "logS"):
        if (
            column in output
            and output[column]
            .map(lambda value: isinstance(value, (list, tuple, np.ndarray)))
            .any()
        ):
            output[column] = output[column].map(
                lambda value: (
                    json.dumps([None if pd.isna(v) else float(v) for v in value])
                    if isinstance(value, (list, tuple, np.ndarray))
                    else value
                )
            )
    output.to_csv(path, index=False)
    return _local_entry(path, Path(remote_root) / relative, model_visible=model_visible)


def table_path(manifest, key):
    entry = manifest["settings"]["mixture_learning"]["tables"][key]
    remote = Path(entry["path"])
    path = remote if remote.is_file() else Path(entry["local_path"])
    return checked_file(path, entry["sha256"])


def read_table(manifest, key):
    frame = pd.read_csv(
        table_path(manifest, key),
        dtype={"case_id": str, "curve_id": str, "row_id": str},
        keep_default_na=False,
        float_precision="round_trip",
        na_values={name: [""] for name in ("logS", "logS_true", "logS_pred")},
    )
    for column in ("logS", "logS_true", "logS_pred"):
        if column in frame and not key.endswith("curve_table"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if key.endswith("curve_table"):
        for column in ("f1", "mf1", "logS"):
            if column in frame:
                frame[column] = frame[column].map(
                    lambda value: np.asarray(json.loads(value), dtype=float)
                )
    return frame


def _smoke_solutes(observations, examples):
    """Choose whole identities; Figure3 eligibility never filters Figure2 rows."""
    from msol.utils import get_mw

    candidates = []
    for (solute, temperature), rows in observations.groupby(
        ["solute_smiles", "temperature_K"], sort=True
    ):
        binary = rows.loc[rows.kind.eq("binary")]
        if binary.solvent_system.nunique() < 4:
            continue
        originally_exact = ~rows.fully_dissolved.astype(bool)
        cap_exercise = bool(
            (
                rows.loc[originally_exact, "concentration (mol/L solvent)"]
                * float(get_mw(solute))
                > 100
            ).any()
        )
        candidates.append((not cap_exercise, str(solute), float(temperature)))
    if not candidates or all(candidate[0] for candidate in candidates):
        raise ValueError(
            "Smoke requires a frozen Figure3 unit with >=4 binary systems and an exact >100 g/L observation"
        )
    selected = set(examples.solute_smiles)
    selected.add(min(candidates)[1])
    # Figure2 selection is response-blind, independently of Figure3's cap exercise.
    figure2 = set(examples.solute_smiles)
    figure2.add(min(candidate[1] for candidate in candidates))
    return sorted(selected | figure2), sorted(figure2)


def _batches(solutes, counts, limit):
    batch, size = [], 0
    for solute in sorted(solutes):
        count = int(counts.get(solute, 0))
        if batch and size + count > limit:
            yield batch
            batch, size = [], 0
        batch.append(solute)
        size += count
    if batch:
        yield batch


def _plan_shards(owners, figure2, cases, systems, batch_size, *, figures="all"):
    validate_figures(figures)
    shards = []
    f2_solutes = set(figure2["expected_points"].solute_smiles) | set(
        figure2["example_curves"].solute_smiles
    )
    f3_solutes = set(cases.solute_smiles)
    if figures == "figure3":
        f2_solutes = set()
    counts = (
        systems.groupby("solute_smiles").curve_id.nunique().to_dict()
        if len(systems)
        else {}
    )
    if figures == "all" and len(figure2["curve_table"]):
        f2_counts = figure2["curve_table"].groupby("solute_smiles").size().to_dict()
        counts = {
            solute: max(counts.get(solute, 0), f2_counts.get(solute, 0))
            for solute in f2_solutes | f3_solutes
        }
    for fold in range(5):
        owned = {
            solute
            for solute in f2_solutes | f3_solutes
            if int(owners[solute]["fold"]) == fold
        }
        if owned:
            shards.append(
                {
                    "id": f"inference-fold{fold}",
                    "kind": "inference",
                    "owner_fold": fold,
                    "solutes": sorted(owned),
                }
            )
        for kind, solutes in (
            ("figure2-native", f2_solutes & owned),
            ("figure3-fit", f3_solutes & owned),
        ):
            for index, batch in enumerate(_batches(solutes, counts, batch_size)):
                shards.append(
                    {
                        "id": f"{kind}-fold{fold}-{index:03d}",
                        "kind": kind,
                        "owner_fold": fold,
                        "solutes": batch,
                    }
                )
    if figures == "figure3":
        for shard in shards:
            shard["figures"] = figures
    return shards


def prepare_run(
    run_dir,
    *,
    publication_manifest,
    inputs,
    smoke=False,
    batch_size=50,
    interaction_transfer=None,
    figures="all",
):
    """Prepare one exact Figure2 and paired whole-system Figure3 inventory."""
    from .data import (
        build_cases,
        isolated_views,
        mask_observations,
        normalize_observations,
        systems_inventory,
    )
    from .support import example_grid, prepare_figure2

    transfer = validate_interaction_transfer(interaction_transfer)
    validate_figures(figures)
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")
    if set(inputs) != set(INPUT_NAMES):
        raise ValueError(
            f"Expected six frozen inputs {list(INPUT_NAMES)}; received {sorted(inputs)}"
        )
    parent = load_manifest(publication_manifest)
    repository = Path.cwd().resolve()
    run = Path(run_dir).resolve()
    try:
        local_root = run.relative_to(repository).as_posix()
    except ValueError as exc:
        raise ValueError(f"Run directory must be repository-relative: {run}") from exc
    bound_inputs = {}
    for name in INPUT_NAMES:
        entry = dict(inputs[name])
        path = Path(entry.get("local_path") or entry.get("path", ""))
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen input {name}: {path}")
        checked_file(path, entry["sha256"])
        entry["local_path"] = path.resolve().relative_to(repository).as_posix()
        bound_inputs[name] = {
            key: entry[key] for key in ("path", "local_path", "sha256")
        }
    if (
        bound_inputs["snapshot"]["sha256"] != parent["snapshot"]["sha256"]
        or bound_inputs["descriptors"]["sha256"]
        != parent["snapshot"]["inputs"]["features"]["sha256"]
    ):
        raise ValueError("Snapshot/descriptors differ from accepted publication inputs")
    for name in INPUT_NAMES[2:]:
        if bound_inputs[name]["sha256"] != parent["artifacts"][name]["sha256"]:
            raise ValueError(
                f"Frozen input differs from accepted publication artifact: {name}"
            )
    inventory = source_files(repository)
    configuration = {
        "parent_manifest_sha256": sha256_file(publication_manifest),
        "source_files": inventory,
        "source_sha256": object_hash(inventory),
        "inputs": bound_inputs,
        "smoke": bool(smoke),
        "batch_size": batch_size,
        "binary_support": BINARY_SUPPORT,
        "binary_support_sizes": list(SUPPORT_SIZES),
        "reveal_seeds": list(REVEAL_SEEDS),
        "observation_modes": list(OBSERVATION_MODES),
        "figure2_estimator": "msol_fs_anchored_ag",
        "figure2_j_mode": "fixed_zero_shot",
    }
    if transfer is not None:
        configuration["interaction_transfer"] = transfer
    if figures != "all":
        configuration["figures"] = figures
    destination = run / "publication_manifest.json"
    if destination.exists():
        existing = load_manifest(destination)
        prior = existing["settings"]["mixture_learning"]
        if (
            prior.get("figures", "all") != figures
            or prior.get("interaction_transfer") != transfer
            or any(prior.get(key) != value for key, value in configuration.items())
        ):
            raise FileExistsError(
                f"Prepared inputs/source/settings changed; choose a new run directory: {run}"
            )
        return destination
    if run.exists() and any(
        path.name not in {"inputs", "sources"} for path in run.iterdir()
    ):
        raise FileExistsError(
            f"Run directory already contains unrelated or interrupted work: {run}"
        )
    raw = pd.read_csv(
        bound_inputs["snapshot"]["local_path"], dtype={"row_id": str}, low_memory=False
    )
    observations, exclusions = normalize_observations(raw)
    known = observations.solute_smiles.isin(parent["owners"])
    missing = observations.loc[
        ~known, ["row_id", "solute_smiles", "solvent_system", "source"]
    ].copy()
    missing["reason"] = "no_pinned_held_out_owner"
    exclusions = pd.concat([exclusions, missing], ignore_index=True)
    observations = observations.loc[known].copy()
    examples = pd.read_csv(bound_inputs["example_curves"]["local_path"])
    example_points = pd.read_csv(
        bound_inputs["example_points"]["local_path"], dtype={"row_id": str}
    )
    if smoke:
        selected, figure2_solutes = _smoke_solutes(observations, examples)
    else:
        selected = sorted(set(observations.solute_smiles) | set(examples.solute_smiles))
        figure2_solutes = selected
    for solute in selected:
        verify_owner(parent, solute)
    prepared_figure2 = prepare_figure2(
        observations, examples, example_points, owners=parent["owners"]
    )
    figure2 = {
        name: _subset(frame, figure2_solutes)
        if "solute_smiles" in frame
        else frame.copy()
        for name, frame in prepared_figure2.items()
    }
    priming_keys = ["solute_smiles", "solvent_system", "temperature_K"]
    priming_columns = priming_keys + ["solvent_smiles_1", "solvent_smiles_2"]
    eligible_keys = (
        prepared_figure2["learning_cohort"]
        .loc[prepared_figure2["learning_cohort"].eligible_exact_endpoints, priming_keys]
        .drop_duplicates()
    )
    priming = prepared_figure2["curve_table"].merge(
        eligible_keys, on=priming_keys, validate="one_to_one"
    )[priming_columns]
    figure2["priming_curves"] = pd.concat(
        [priming, prepared_figure2["example_curves"][priming_columns]],
        ignore_index=True,
    ).drop_duplicates(priming_keys)
    if smoke:
        figure2["eligibility_funnel"]["stage"] = (
            "full_frozen_input/" + figure2["eligibility_funnel"].stage
        )
        figure2["eligibility_funnel"] = pd.concat(
            [
                figure2["eligibility_funnel"],
                pd.DataFrame(
                    [
                        {
                            "stage": "selected_exact_curves",
                            "unit": "isotherms",
                            "count": len(figure2["curve_table"]),
                        },
                        {
                            "stage": "selected_binary_queries",
                            "unit": "points",
                            "count": int(
                                (
                                    ~figure2["expected_points"].is_endpoint.astype(bool)
                                ).sum()
                            ),
                        },
                        {
                            "stage": "selected_exact_pure_medians",
                            "unit": "factors",
                            "count": len(figure2["pure_support"]),
                        },
                    ]
                ),
            ],
            ignore_index=True,
        )
    observations = observations.loc[observations.solute_smiles.isin(selected)].copy()
    cases, split, eligibility = build_cases(observations, parent["owners"])
    systems = systems_inventory(observations, parent["owners"])
    views = isolated_views(cases, split, observations)
    run_id = run.name + "-" + object_hash(configuration)[:12]
    remote_root = str(Path(parent["publication_root"]) / "mixture_learning" / run_id)
    run.mkdir(parents=True, exist_ok=True)
    tables = {}
    figure2_model_inputs = {
        "curve_table",
        "priming_curves",
        "expected_points",
        "learning_cohort",
        "pure_support",
        "pure_support_audit",
        "example_curves",
    }
    for name, frame in figure2.items():
        tables[f"figure2/{name}"] = _write_table(
            run,
            remote_root,
            f"figure2/{name}",
            frame,
            model_visible=name in figure2_model_inputs,
        )
    for name, frame in {
        "cases": cases,
        "systems": systems,
        "split_manifest": split,
        "query_coordinates": views["query_coordinates"],
        "exclusions": exclusions,
        "eligibility_exclusions": eligibility,
    }.items():
        tables[f"figure3/{name}"] = _write_table(
            run,
            remote_root,
            f"figure3/{name}",
            frame,
            model_visible=name not in {"exclusions", "eligibility_exclusions"},
        )
    for mode in OBSERVATION_MODES:
        for name in ("visible_pure", "binary_support", "query_truth"):
            visible, evaluator = mask_observations(views[name], observation_mode=mode)
            key = f"figure3/{mode}/{name}"
            tables[key] = _write_table(
                run, remote_root, key, visible, model_visible=name != "query_truth"
            )
            if name == "query_truth":
                tables[f"figure3/{mode}/evaluator_truth"] = _write_table(
                    run,
                    remote_root,
                    f"figure3/{mode}/evaluator_truth",
                    evaluator,
                    model_visible=False,
                )
    frozen_predictions = pd.read_csv(bound_inputs["example_predictions"]["local_path"])
    label = "model" if "model" in frozen_predictions else "series"
    frozen_fc = frozen_predictions.loc[
        frozen_predictions[label].isin(["Fusion Cycle", "Fusion Cycle-ZS"])
    ].copy()
    if frozen_fc.empty:
        raise ValueError("Frozen example predictions contain no raw Fusion Cycle lines")
    allowed = [
        column
        for column in (
            "curve_index",
            "solute_smiles",
            "solvent_system",
            "solvent_smiles_1",
            "solvent_smiles_2",
            "temperature_K",
            "f1",
            "mf1",
            "mole_fraction_1",
            "mole_fraction_2",
            "volume_fraction_1",
            "volume_fraction_2",
            label,
            "logS_pred",
        )
        if column in frozen_fc
    ]
    tables["figure2/frozen_fc_examples"] = _write_table(
        run, remote_root, "figure2/frozen_fc_examples", frozen_fc[allowed]
    )
    example_coordinates = example_grid(
        figure2["example_curves"],
        frozen_fc[[name for name in allowed if name not in {label, "logS_pred"}]],
    )
    tables["figure2/example_coordinates"] = _write_table(
        run, remote_root, "figure2/example_coordinates", example_coordinates
    )
    shared = {}
    for name in ("descriptors", "fusion_cycle_cache"):
        source = Path(bound_inputs[name]["local_path"])
        target = run / "inputs" / f"{name}.csv"
        shutil.copyfile(source, target)
        shared[name] = _local_entry(target, Path(remote_root) / "inputs" / target.name)
    if figures == "figure3":
        # Retain exact priming inputs, but do not upload evaluator/unused Figure 2 tables.
        required_priming = {
            "curve_table",
            "pure_support",
            "example_curves",
            "example_coordinates",
            "priming_curves",
        }
        for key, entry in tables.items():
            if key.startswith("figure2/"):
                entry["model_visible"] = key.split("/")[1] in required_priming
        shared.pop("fusion_cycle_cache")
    code = run / "code"
    for name, digest in inventory.items():
        target = contained_path(code, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_source_path(repository, name), target)
        checked_file(target, digest)
    manifest = copy.deepcopy(parent)
    manifest["settings"]["mixture_learning"] = {
        **configuration,
        "run_id": run_id,
        "root": remote_root,
        "local_root": local_root,
        "selected_solutes": selected,
        "tables": tables,
        "shared_inputs": shared,
        "shards": _plan_shards(
            parent["owners"], figure2, cases, systems, batch_size, figures=figures
        ),
    }
    save_manifest(destination, manifest)
    return destination


def shard_record(manifest, shard_id):
    matches = [
        record
        for record in manifest["settings"]["mixture_learning"]["shards"]
        if record["id"] == shard_id
    ]
    if len(matches) != 1:
        raise ValueError(f"Unknown or duplicate mixture shard: {shard_id}")
    return matches[0]


def execution_root(manifest, manifest_path):
    settings = manifest["settings"]["mixture_learning"]
    remote = Path(settings["root"])
    return (
        remote
        if Path(manifest_path).resolve().is_relative_to(remote)
        else Path(settings["local_root"])
    )


def shard_parameters(manifest, manifest_path, shard_id):
    shard = shard_record(manifest, shard_id)
    transfer = validate_interaction_transfer(
        manifest["settings"]["mixture_learning"].get("interaction_transfer")
    )
    parameters = {
        "publication_root": manifest["publication_root"],
        "manifest_path": str(manifest_path),
        "mixture_run_id": manifest["settings"]["mixture_learning"]["run_id"],
        "shard_id": shard_id,
        "owner_fold": shard["owner_fold"],
        "kind": shard["kind"],
    }
    if transfer is not None:
        parameters["interaction_transfer"] = transfer
    figures = validate_figures(
        manifest["settings"]["mixture_learning"].get("figures", "all")
    )
    if figures != "all":
        parameters["figures"] = figures
    return parameters


def _shared_path(manifest, name):
    entry = manifest["settings"]["mixture_learning"]["shared_inputs"][name]
    path = Path(entry["path"])
    return checked_file(
        path if path.is_file() else entry["local_path"], entry["sha256"]
    )


def _subset(frame, solutes):
    return frame.loc[frame.solute_smiles.isin(solutes)].copy()


def _inference_context(manifest, fold, selected, parameters):
    """Share the exact owner-model priming convention across run scopes."""
    from msol.models import AutoGluonEndpoint
    from msol.pipeline import endpoint_pairs, fc_endpoints_by_triple

    from .support import (
        exact_endpoint_medians,
        example_grid,
        load_owner_model,
        prime_model,
    )

    table = _subset(read_table(manifest, "figure2/curve_table"), selected)
    measured = exact_endpoint_medians(
        _subset(read_table(manifest, "figure2/pure_support"), selected)
    )
    examples = _subset(read_table(manifest, "figure2/example_curves"), selected)
    grid = example_grid(
        examples, _subset(read_table(manifest, "figure2/example_coordinates"), selected)
    )
    union = pd.concat([table, grid], ignore_index=True).drop_duplicates(
        ["solute_smiles", "solvent_system", "temperature_K"]
    )
    model, model_path, provenance = load_owner_model(
        manifest, fold, parameters=parameters
    )
    endpoint = AutoGluonEndpoint.load(model_path / "endpoint_autogluon")
    if endpoint._offsets:
        raise ValueError(
            "Mixture inference requires an unanchored saved endpoint model"
        )
    priming = read_table(manifest, "figure2/priming_curves")
    priming = priming.loc[
        priming.solute_smiles.map(
            lambda solute: int(manifest["owners"][solute]["fold"]) == fold
        )
    ]
    pairs = set(endpoint_pairs(union)) | set(endpoint_pairs(priming)) | set(measured)
    raw = fc_endpoints_by_triple(endpoint, sorted(pairs))
    prime_model(model, priming, raw, manifest, fold)
    return model, endpoint, provenance, union, raw


def _write_figure3_priors(manifest, selected, fold, model, endpoint, output):
    from msol.paper_workflow.provenance import fold_entry

    from .priors import build_priors

    entry = fold_entry(manifest, 100, fold)
    validated = {
        solute: {
            "seed": 100,
            "fold": fold,
            "j_train_solutes": entry["training_solutes"]["msol"],
            "endpoint_train_solutes": entry["training_solutes"].get(
                "endpoint_autogluon", entry["training_solutes"]["msol"]
            ),
        }
        for solute in selected
    }
    systems = _subset(read_table(manifest, "figure3/systems"), selected)
    for mode in OBSERVATION_MODES:
        pure = _subset(read_table(manifest, f"figure3/{mode}/visible_pure"), selected)
        priors = build_priors(
            systems,
            pure,
            model,
            endpoint,
            validated_owners=validated,
            observation_mode=mode,
        )
        directory = output / "figure3" / mode
        directory.mkdir(parents=True, exist_ok=True)
        priors.to_csv(directory / "priors.csv", index=False)


def run_shard(publication_manifest, shard_id):
    """Execute model-visible tables only; emit no scheduler state or receipts."""
    from .support import exact_endpoint_medians, support_predictions

    manifest = load_manifest(publication_manifest)
    verify_code(manifest)
    shard = shard_record(manifest, shard_id)
    settings = manifest["settings"]["mixture_learning"]
    figures = validate_figures(settings.get("figures", "all"))
    root = execution_root(manifest, publication_manifest)
    output = root / "results" / shard_id
    output.mkdir(parents=True, exist_ok=True)
    selected = set(shard["solutes"])
    fold = int(shard["owner_fold"])
    owners = {solute: manifest["owners"][solute] for solute in sorted(selected)}
    parameters = {"owner_fold": fold}
    if shard["kind"] == "inference":
        parameters.update(
            descriptor_path=str(_shared_path(manifest, "descriptors")),
            descriptor_sha256=settings["shared_inputs"]["descriptors"]["sha256"],
        )
        if figures == "all":
            parameters.update(
                cache_path=str(_shared_path(manifest, "fusion_cycle_cache")),
                cache_sha256=settings["shared_inputs"]["fusion_cycle_cache"]["sha256"],
            )
    provenance = {}
    if shard["kind"] == "inference" and figures == "figure3":
        model, endpoint, provenance, _, _ = _inference_context(
            manifest, fold, selected, parameters
        )
        _write_figure3_priors(manifest, selected, fold, model, endpoint, output)
    elif shard["kind"] in {"inference", "figure2-native"}:
        table = _subset(read_table(manifest, "figure2/curve_table"), selected)
        expected = _subset(read_table(manifest, "figure2/expected_points"), selected)
        support = _subset(read_table(manifest, "figure2/pure_support"), selected)
        measured = exact_endpoint_medians(support)
        examples = _subset(read_table(manifest, "figure2/example_curves"), selected)
        f2owners = {
            solute: owner
            for solute, owner in owners.items()
            if solute in set(expected.solute_smiles) | set(examples.solute_smiles)
        }
        f2output = output / "figure2"
        f2output.mkdir(exist_ok=True)
        parameters["example_curves"] = examples
        parameters["example_coordinates"] = _subset(
            read_table(manifest, "figure2/example_coordinates"), selected
        )
        if shard["kind"] == "figure2-native":
            import scipy

            if scipy.__version__ != "1.14.1":
                raise RuntimeError(
                    f"Native mixture fitting requires scipy==1.14.1; installed {scipy.__version__}"
                )
            support_predictions(
                manifest,
                {**parameters, "series": ["UNIFAC", "Lovette"]},
                f2output,
                table,
                measured,
                expected,
                support,
                f2owners,
            )
        else:
            from .support import (
                freeze_figure2_j,
                inference_example_predictions,
                learning_predictions,
            )

            model, endpoint, provenance, union, raw = _inference_context(
                manifest, fold, selected, parameters
            )
            frozen = freeze_figure2_j(model, union, raw)
            frozen.to_csv(f2output / "frozen_j.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "solute_smiles": key[0],
                        "solvent_smiles_1": key[1],
                        "temperature_K": key[2],
                        "logS_raw": value,
                    }
                    for key, value in sorted(raw.items())
                ],
                columns=[
                    "solute_smiles",
                    "solvent_smiles_1",
                    "temperature_K",
                    "logS_raw",
                ],
            ).to_csv(f2output / "raw_endpoints.csv", index=False)
            support_predictions(
                manifest,
                {
                    **parameters,
                    "series": ["MSol-FS", "Fusion Cycle Ref-Ens", "Log-Linear"],
                },
                f2output,
                table,
                measured,
                expected,
                support,
                f2owners,
                owner_model=model,
                j_predictions=frozen,
            )
            learning_predictions(
                manifest,
                parameters,
                f2output,
                table,
                measured,
                expected,
                f2owners,
                owner_model=model,
                raw_endpoints=raw,
                j_predictions=frozen,
                min_support_obs=endpoint.min_support_obs,
            )
            frozen_fc = _subset(
                read_table(manifest, "figure2/frozen_fc_examples"), selected
            )
            example_parameters = {**parameters, "frozen_example_predictions": frozen_fc}
            inference_example_predictions(
                manifest,
                example_parameters,
                examples,
                measured,
                f2owners,
                f2output,
                owner_model=model,
                raw_endpoints=raw,
                j_predictions=frozen,
            )
            _write_figure3_priors(manifest, selected, fold, model, endpoint, output)
    elif shard["kind"] == "figure3-fit":
        import scipy

        if scipy.__version__ != "1.14.1":
            raise RuntimeError(
                f"Native mixture fitting requires scipy==1.14.1; installed {scipy.__version__}"
            )
        from .fit import fit_shard

        cases = _subset(read_table(manifest, "figure3/cases"), selected)
        systems = _subset(read_table(manifest, "figure3/systems"), selected)
        query = _subset(read_table(manifest, "figure3/query_coordinates"), selected)
        inference_shard = shard_record(manifest, f"inference-fold{fold}")
        validate_shard_receipt(
            manifest, inference_shard, root / "results" / inference_shard["id"]
        )
        fit_cache = {}
        for mode in OBSERVATION_MODES:
            priors_path = (
                root
                / "results"
                / f"inference-fold{fold}"
                / "figure3"
                / mode
                / "priors.csv"
            )
            priors = _subset(
                pd.read_csv(priors_path, float_precision="round_trip"), selected
            )
            pure = _subset(
                read_table(manifest, f"figure3/{mode}/visible_pure"), selected
            )
            support = _subset(
                read_table(manifest, f"figure3/{mode}/binary_support"), selected
            )
            predictions, diagnostics = fit_shard(
                cases,
                systems,
                pure,
                support,
                query,
                priors,
                observation_mode=mode,
                _fit_cache=fit_cache,
                interaction_transfer=validate_interaction_transfer(
                    settings.get("interaction_transfer")
                ),
            )
            directory = output / "figure3" / mode
            directory.mkdir(parents=True, exist_ok=True)
            predictions.to_csv(directory / "predictions.csv", index=False)
            diagnostics.to_csv(directory / "fit_diagnostics.csv", index=False)
    else:
        raise ValueError(f"Unknown mixture shard kind: {shard['kind']}")
    _validate_shard_tables(manifest, shard, output)
    outputs = {
        path.relative_to(output).with_suffix("").as_posix(): csv_signature(path)
        for path in sorted(output.rglob("*.csv"))
    }
    required = expected_outputs(shard)
    if required - outputs.keys():
        raise ValueError(
            f"Incomplete scientific shard {shard_id}: {sorted(required - outputs.keys())}"
        )
    return {
        "result_dir": str(output),
        "outputs": outputs,
        "models": [],
        "model_provenance": provenance,
    }


def expected_outputs(shard):
    if shard.get("figures") == "figure3" and shard["kind"] == "inference":
        return {f"figure3/{mode}/priors" for mode in OBSERVATION_MODES}
    if shard["kind"] == "figure3-fit":
        return {
            f"figure3/{mode}/{stem}"
            for mode in OBSERVATION_MODES
            for stem in ("predictions", "fit_diagnostics")
        }
    required = {
        f"figure2/{stem}"
        for stem in (
            "few_shot_predictions",
            "few_shot_unavailable_points",
            "few_shot_coverage",
        )
    }
    if shard["kind"] == "inference":
        required |= {
            f"figure2/{stem}"
            for stem in (
                "learning_curve_points",
                "learning_curve_coverage",
                "revealed_support",
                "example_predictions",
                "example_unavailable",
                "frozen_j",
                "raw_endpoints",
            )
        }
        required |= {f"figure3/{mode}/priors" for mode in OBSERVATION_MODES}
    else:
        required |= {
            "figure2/native_example_predictions",
            "figure2/native_example_unavailable",
            "figure2/native_fit_diagnostics",
        }
    return required


def validate_shard_receipt(manifest, shard, result_dir, *, parameters=None):
    """Authenticate ordinary SUCCESS receipts and every declared table."""
    from msol.paper_workflow.receipts import verify_binding

    result_dir = Path(result_dir)
    receipt = json.loads((result_dir / "receipt.json").read_text())
    settings = manifest["settings"]["mixture_learning"]
    actual = receipt.get("parameters", {})
    if actual.get("figures", "all") != validate_figures(settings.get("figures", "all")):
        raise ValueError("Shard receipt figure scope differs from manifest")
    if actual.get("interaction_transfer") != validate_interaction_transfer(
        settings.get("interaction_transfer")
    ):
        raise ValueError("Shard receipt interaction transfer differs from manifest")
    verify_binding(
        receipt,
        stage="mixture_learning",
        parameters=actual if parameters is None else parameters,
        input_sha256=manifest["snapshot"]["sha256"],
        code_sha256=settings["source_sha256"],
        label="Shard receipt",
    )
    for field, expected in (
        ("shard_id", shard["id"]),
        ("kind", shard["kind"]),
        ("owner_fold", shard["owner_fold"]),
        ("mixture_run_id", settings["run_id"]),
        ("publication_root", manifest["publication_root"]),
    ):
        if actual.get(field) != expected:
            raise ValueError(
                f"Shard receipt parameters mismatch {shard['id']}: {field}"
            )
    outputs = receipt.get("outputs", {})
    if not isinstance(outputs, dict) or expected_outputs(shard) - outputs.keys():
        raise ValueError(f"Shard receipt omits required tables: {shard['id']}")
    for key, signature in outputs.items():
        path = contained_path(result_dir, key + ".csv")
        checked_file(path, signature["sha256"])
        if csv_signature(path)["rows"] != signature["rows"]:
            raise ValueError(f"Shard output row count mismatch: {key}")
    return receipt


def _csv(path):
    frame = pd.read_csv(
        path,
        dtype={"case_id": str, "curve_id": str, "row_id": str},
        keep_default_na=False,
        float_precision="round_trip",
        na_values={name: [""] for name in ("logS", "logS_true", "logS_pred")},
    )
    for column in ("logS", "logS_true", "logS_pred", "f1", "mf1"):
        if column in frame:
            frame[column] = pd.to_numeric(
                frame[column].replace("", np.nan), errors="raise"
            )
    return frame


def _identity_rows(frame, keys, expected, label):
    if (
        frame.duplicated(keys).any()
        or set(frame[keys].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError(f"Incomplete or duplicate {label} accounting")


def _validate_shard_tables(manifest, shard, output):
    """Prove query accounting independently of finite prediction coverage."""
    selected = set(shard["solutes"])
    if (
        shard["kind"] in {"inference", "figure2-native"}
        and manifest["settings"]["mixture_learning"].get("figures", "all") == "all"
    ):
        expected = _subset(read_table(manifest, "figure2/expected_points"), selected)
        labels = (
            ("MSol-FS", "Fusion Cycle Ref-Ens", "Log-Linear")
            if shard["kind"] == "inference"
            else ("UNIFAC", "Lovette")
        )
        available = _csv(output / "figure2/few_shot_predictions.csv")
        missing = _csv(output / "figure2/few_shot_unavailable_points.csv")
        wanted = {(str(row), label) for row in expected.row_id for label in labels}
        _identity_rows(
            pd.concat([available, missing], ignore_index=True),
            ["row_id", "series"],
            wanted,
            "Figure2 query",
        )
        if not np.isfinite(
            pd.to_numeric(available.logS_pred, errors="coerce")
        ).all() or (len(missing) and missing.reason.eq("").any()):
            raise ValueError("Figure2 invalid availability evidence")
        from .support import example_grid

        examples = _subset(read_table(manifest, "figure2/example_curves"), selected)
        grid = example_grid(
            examples,
            _subset(read_table(manifest, "figure2/example_coordinates"), selected),
        )
        stems = (
            ("example_predictions", "example_unavailable")
            if shard["kind"] == "inference"
            else ("native_example_predictions", "native_example_unavailable")
        )
        example_rows = pd.concat(
            [_csv(output / "figure2" / (stem + ".csv")) for stem in stems],
            ignore_index=True,
        )
        example_rows["fraction_key"] = example_rows.f1.round(12)
        example_rows["mole_fraction_key"] = example_rows.mf1.round(12)
        example_labels = (
            ("MSol", "MSol-FS", "Fusion Cycle", "Fusion Cycle Ref-Ens")
            if shard["kind"] == "inference"
            else ("UNIFAC", "Lovette")
        )
        _identity_rows(
            example_rows,
            ["curve_index", "model", "fraction_key", "mole_fraction_key"],
            {
                (row.curve_index, label, round(row.f1, 12), round(row.mf1, 12))
                for row in grid.itertuples()
                for label in example_labels
            },
            "Figure2 example grid",
        )
        if shard["kind"] == "inference":
            from .manifest import FIGURE2_SUPPORT_SIZES

            cohort = _subset(read_table(manifest, "figure2/learning_cohort"), selected)
            eligible = cohort.loc[
                cohort.eligible_exact_endpoints.astype(bool)
                & ~cohort.is_endpoint.astype(bool)
            ]
            learning = _csv(output / "figure2/learning_curve_points.csv")
            wanted = {
                (str(row), n, seed)
                for row in eligible.row_id
                for n in FIGURE2_SUPPORT_SIZES
                for seed in REVEAL_SEEDS
            }
            _identity_rows(
                learning, ["row_id", "n_requested", "seed"], wanted, "Figure2 reveal"
            )
            main = available.loc[
                available.series.eq("MSol-FS") & available.row_id.isin(eligible.row_id),
                ["row_id", "logS_pred"],
            ]
            for seed in REVEAL_SEEDS:
                all_reveal = learning.loc[
                    learning.n_requested.eq(100000) & learning.seed.eq(seed),
                    ["row_id", "logS_pred"],
                ]
                joined = main.merge(
                    all_reveal,
                    on="row_id",
                    how="outer",
                    validate="one_to_one",
                    suffixes=("", "_all"),
                    indicator=True,
                )
                if not joined._merge.eq("both").all() or not np.allclose(
                    joined.logS_pred.to_numpy(float),
                    joined.logS_pred_all.to_numpy(float),
                    atol=1e-8,
                    rtol=1e-8,
                ):
                    raise ValueError(
                        "Figure2 All reveal differs from measured fixed-J predictions"
                    )
    if shard["kind"] == "inference":
        from .priors import decode_prior

        systems = _subset(read_table(manifest, "figure3/systems"), selected)
        units = systems[["solute_smiles", "temperature_K"]].drop_duplicates()
        for mode in OBSERVATION_MODES:
            priors = _csv(output / "figure3" / mode / "priors.csv")
            wanted = {
                (solute, temperature, mode, label)
                for solute, temperature in units.itertuples(index=False, name=None)
                for label in ("Scenario A", "Scenario D")
            }
            _identity_rows(
                priors,
                ["solute_smiles", "temperature_K", "observation_mode", "series"],
                wanted,
                "Figure3 prior",
            )
            for record in priors.to_dict("records"):
                decode_prior(record)
    if shard["kind"] == "figure3-fit":
        from .manifest import SERIES

        cases = _subset(read_table(manifest, "figure3/cases"), selected)
        query = _subset(read_table(manifest, "figure3/query_coordinates"), selected)
        for mode in OBSERVATION_MODES:
            predictions = _csv(output / "figure3" / mode / "predictions.csv")
            diagnostics = _csv(output / "figure3" / mode / "fit_diagnostics.csv")
            wanted = {
                (row.case_id, mode, label, row.curve_id, str(row.row_id))
                for row in query.itertuples()
                for label in SERIES
            }
            _identity_rows(
                predictions,
                ["case_id", "observation_mode", "series", "curve_id", "row_id"],
                wanted,
                "Figure3 query",
            )
            _identity_rows(
                diagnostics,
                ["case_id", "observation_mode", "series"],
                {
                    (case_id, mode, label)
                    for case_id in cases.case_id
                    for label in SERIES
                },
                "Figure3 fit",
            )
            from .fit import validate_transfer_diagnostics

            validate_transfer_diagnostics(
                diagnostics,
                validate_interaction_transfer(
                    manifest["settings"]["mixture_learning"].get("interaction_transfer")
                ),
            )
            finite = np.isfinite(
                pd.to_numeric(predictions.logS_pred, errors="coerce").to_numpy(float)
            )
            if ((~finite) & predictions.reason.eq("").to_numpy()).any():
                raise ValueError("Figure3 unavailable query lacks a reason")


def _attach_figure2_truth(frame, truth, *, learning=False):
    """Join evaluator-only responses after checking original physical geometry."""
    metadata = [
        "solute_smiles",
        "solvent_system",
        "temperature_K",
        "f1",
        "mf1",
        "mole_fraction_1",
        "mole_fraction_2",
        "solvent_smiles_1",
        "solvent_smiles_2",
        "is_endpoint",
        "cv_seed",
        "fold",
    ]
    if not learning:
        metadata.append("seed")
    columns = ["row_id", *metadata, "logS_true"]
    reference = truth[columns].rename(
        columns={name: "__truth_" + name for name in columns if name != "row_id"}
    )
    joined = frame.drop(columns=["logS_true"], errors="ignore").merge(
        reference, on="row_id", how="left", validate="many_to_one", indicator=True
    )
    if not joined._merge.eq("both").all():
        raise ValueError("Figure2 output contains unknown evaluator row identities")
    strings = {
        "solute_smiles",
        "solvent_system",
        "solvent_smiles_1",
        "solvent_smiles_2",
        "is_endpoint",
    }
    for column in metadata:
        if column not in frame:
            raise ValueError(f"Figure2 output omits physical metadata: {column}")
        actual, expected = joined[column], joined["__truth_" + column]
        matches = (
            actual.eq(expected).all()
            if column in strings
            else np.allclose(
                actual.to_numpy(float), expected.to_numpy(float), atol=1e-12, rtol=0
            )
        )
        if not matches:
            raise ValueError(
                f"Figure2 output changed physical geometry/owner: {column}"
            )
    joined["logS_true"] = joined["__truth_logS_true"]
    if "logS_pred" in joined:
        joined["logS_pred"] = pd.to_numeric(joined.logS_pred, errors="raise")
    return joined.drop(
        columns=["_merge", *["__truth_" + name for name in columns if name != "row_id"]]
    )


def _learning_metrics(points):
    from msol.paper_workflow.evaluation import few_shot_metrics

    columns = [
        "series",
        "solute_smiles",
        "n_requested",
        "seed",
        "fold",
        "cv_seed",
        "n_support",
        "n_curves",
        "n_points",
        "n_isotherms",
        "n_labeled_curves",
        "n_missing_temperature_points",
        "rmse_log",
        "rmse_g_l",
        "spearman",
        "spearman_per_solute",
        "pearson_per_solute",
        "synergy_balanced_accuracy",
    ]
    rows = []
    for (series, solute, requested, seed), unit in points.groupby(
        ["series", "solute_smiles", "n_requested", "seed"], sort=True
    ):
        metric = few_shot_metrics(unit)
        rows.append(
            {
                "series": series,
                "solute_smiles": solute,
                "n_requested": requested,
                "seed": seed,
                "fold": unit.fold.iloc[0],
                "cv_seed": unit.cv_seed.iloc[0],
                "n_support": unit.n_support.iloc[0],
                "n_curves": metric["n_isotherms"],
                **metric,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _assemble_figure2(manifest, gathered, report):
    from msol.paper_workflow.evaluation import (
        common_prediction_points,
        query_rows,
        source_metric_reports,
        summarize_learning_curve,
        validate_full_reveal,
    )

    from .manifest import FIGURE2_SUPPORT_SIZES
    from .support import SERIES, _figure2_summary, _score_figure2, example_grid

    report.mkdir(parents=True, exist_ok=True)
    paths = {}

    def save(name, frame):
        path = report / (name + ".csv")
        frame.to_csv(path, index=False)
        paths[name] = str(path)
        return frame

    def combined(name, columns=()):
        parts = gathered.get("figure2/" + name, [])
        return (
            pd.concat(parts, ignore_index=True)
            if parts
            else pd.DataFrame(columns=list(columns))
        )

    truth = read_table(manifest, "figure2/evaluator_truth")
    expected = read_table(manifest, "figure2/expected_points")
    if truth.row_id.duplicated().any() or set(truth.row_id) != set(expected.row_id):
        raise ValueError(
            "Figure2 evaluator membership differs from prepared coordinates"
        )
    available = combined("few_shot_predictions")
    missing = combined("few_shot_unavailable_points")
    wanted = {(str(row), label) for row in expected.row_id for label in SERIES}
    _identity_rows(
        pd.concat([available, missing], ignore_index=True),
        ["row_id", "series"],
        wanted,
        "five-model Figure2 query",
    )
    predictions = save("few_shot_predictions", _attach_figure2_truth(available, truth))
    if not np.isfinite(predictions[["logS_true", "logS_pred"]].to_numpy(float)).all():
        raise ValueError("Figure2 available predictions or exact truth are nonfinite")
    save("endpoint_predictions", predictions.loc[predictions.is_endpoint.astype(bool)])
    save("few_shot_unavailable_points", _attach_figure2_truth(missing, truth))
    coverage = combined("few_shot_coverage")
    if coverage.duplicated(["solute_smiles", "series"]).any():
        raise ValueError("Duplicate Figure2 model/solute coverage")
    for row in coverage.itertuples():
        unit = expected.loc[
            expected.solute_smiles.eq(row.solute_smiles)
            & ~expected.is_endpoint.astype(bool)
        ]
        present = predictions.loc[
            predictions.solute_smiles.eq(row.solute_smiles)
            & predictions.series.eq(row.series)
            & ~predictions.is_endpoint.astype(bool)
        ]
        if row.n_expected_query_points != len(unit) or row.n_query_points != len(
            present
        ):
            raise ValueError("Figure2 coverage contradicts original query accounting")
    save("few_shot_coverage", coverage)
    for name in (
        "pure_support_audit",
        "pure_support_source_rows",
        "cleaning_exclusions",
        "curve_eligibility",
        "eligibility_funnel",
    ):
        save(name, read_table(manifest, "figure2/" + name))
    for name in (
        "fc_support_audit",
        "learning_curve_coverage",
        "revealed_support",
        "native_fit_diagnostics",
    ):
        if "figure2/" + name in gathered:
            save(name, combined(name))
    scored = query_rows(predictions)
    metrics = save("available_metrics", _score_figure2(scored))
    save("available_summary", _figure2_summary(metrics))
    frames = {label: scored.loc[scored.series.eq(label)] for label in SERIES}
    common = common_prediction_points(frames)
    common_rows = pd.concat(list(common.values()), ignore_index=True)
    save("common_metrics", _score_figure2(common_rows))
    save("common_summary", _figure2_summary(_score_figure2(common_rows)))
    cases = read_table(manifest, "figure3/cases")
    all_solutes = set(expected.solute_smiles)
    proprietary = (
        set(cases.loc[cases.cohort.eq("proprietary"), "solute_smiles"]) & all_solutes
    )
    cohorts = {
        "all": all_solutes,
        "proprietary": proprietary,
        "literature": all_solutes - proprietary,
    }
    source_units, source_summary, source_coverage = source_metric_reports(
        frames, cohorts, "few_shot"
    )
    save("source_metrics", source_units)
    save("source_summary", source_summary)
    save("source_coverage", source_coverage)

    learning = combined("learning_curve_points")
    learning = _attach_figure2_truth(learning, truth, learning=True)
    cohort = read_table(manifest, "figure2/learning_cohort")
    eligible = cohort.loc[
        cohort.eligible_exact_endpoints.astype(bool) & ~cohort.is_endpoint.astype(bool)
    ]
    _identity_rows(
        learning,
        ["row_id", "n_requested", "seed"],
        {
            (str(row), n, seed)
            for row in eligible.row_id
            for n in FIGURE2_SUPPORT_SIZES
            for seed in REVEAL_SEEDS
        },
        "Figure2 learning query",
    )
    target = predictions.loc[
        predictions.series.eq("MSol-FS") & predictions.row_id.isin(eligible.row_id)
    ]
    for seed in REVEAL_SEEDS:
        validate_full_reveal(
            learning.loc[learning.n_requested.eq(100000) & learning.seed.eq(seed)],
            target,
        )
    save("learning_curve_points", learning)
    metric_units = save("learning_curve", _learning_metrics(learning))
    summary = summarize_learning_curve(metric_units)
    if summary.empty:
        summary = pd.DataFrame(
            columns=[
                "series",
                "n_requested",
                "n_solutes",
                "n_curves",
                "n_points",
                "n_isotherms",
                "n_missing_temperature_points",
                *[
                    metric + suffix
                    for metric in ("rmse_log", "spearman", "synergy_balanced_accuracy")
                    for suffix in ("_mean", "_ci", "_n_valid_solutes")
                ],
            ]
        )
    save("learning_curve_summary", summary)

    examples = save("example_curves", read_table(manifest, "figure2/example_curves"))
    save("example_points", read_table(manifest, "figure2/example_points"))
    example_predictions = pd.concat(
        [combined("example_predictions"), combined("native_example_predictions")],
        ignore_index=True,
    )
    example_missing = pd.concat(
        [combined("example_unavailable"), combined("native_example_unavailable")],
        ignore_index=True,
    )
    example_coordinates = save(
        "example_coordinates", read_table(manifest, "figure2/example_coordinates")
    )
    grids = example_grid(examples, example_coordinates)
    labels = (
        "MSol",
        "MSol-FS",
        "Fusion Cycle",
        "Fusion Cycle Ref-Ens",
        "UNIFAC",
        "Lovette",
    )
    accounted = pd.concat([example_predictions, example_missing], ignore_index=True)
    accounted["fraction_key"] = accounted.f1.round(12)
    accounted["mole_fraction_key"] = accounted.mf1.round(12)
    _identity_rows(
        accounted,
        ["curve_index", "model", "fraction_key", "mole_fraction_key"],
        {
            (row.curve_index, label, round(row.f1, 12), round(row.mf1, 12))
            for row in grids.itertuples()
            for label in labels
        },
        "six-model Figure2 example grid",
    )
    reference = grids.assign(
        fraction_key=grids.f1.round(12), mole_fraction_key=grids.mf1.round(12)
    )
    compared = accounted.merge(
        reference,
        on=["curve_index", "fraction_key", "mole_fraction_key"],
        validate="many_to_one",
        suffixes=("", "_expected"),
    )
    for column in ("solute_smiles", "solvent_smiles_1", "solvent_smiles_2"):
        if not compared[column].eq(compared[column + "_expected"]).all():
            raise ValueError("Figure2 example grid changed physical solvent identities")
    for column in ("temperature_K", "f1", "mf1", "mole_fraction_1", "mole_fraction_2"):
        if not np.allclose(
            compared[column], compared[column + "_expected"], atol=1e-12, rtol=0
        ):
            raise ValueError("Figure2 example grid changed physical composition")
    save("example_predictions", example_predictions)
    save("example_unavailable", example_missing)
    return paths


def assemble_run(publication_manifest, reporting_dir):
    """Validate every standard shard receipt, then join local evaluator truth."""
    from .reporting import assemble_figure3

    manifest = load_manifest(publication_manifest)
    settings = manifest["settings"]["mixture_learning"]
    root, report = Path(settings["local_root"]), Path(reporting_dir)
    verify_code(manifest, repository=root / "code")
    assembler_source_files = source_files(Path(__file__).resolve().parents[4])
    gathered = {}
    for shard in settings["shards"]:
        output = root / "results" / shard["id"]
        jobs = [
            job
            for job in manifest["jobs"]
            if job.get("stage") == "mixture_learning"
            and job.get("parameters", {}).get("mixture_run_id") == settings["run_id"]
            and job["parameters"].get("shard_id") == shard["id"]
        ]
        if len(jobs) > 1:
            raise ValueError(f"Multiple managed attempts for shard {shard['id']}")
        if jobs and jobs[0]["status"] != "SUCCESS":
            raise ValueError(f"Mixture job {jobs[0].get('run_id')} is not SUCCESS")
        receipt = validate_shard_receipt(
            manifest, shard, output, parameters=jobs[0]["parameters"] if jobs else None
        )
        _validate_shard_tables(manifest, shard, output)
        for key in receipt["outputs"]:
            gathered.setdefault(key, []).append(
                _csv(contained_path(output, key + ".csv"))
            )
    figure2 = (
        _assemble_figure2(manifest, gathered, report / "figure2")
        if validate_figures(settings.get("figures", "all")) == "all"
        else {}
    )

    def collected(key):
        parts = gathered.get(key, [])
        if not parts:
            if any(shard["kind"] == "figure3-fit" for shard in settings["shards"]):
                raise ValueError(f"Missing planned Figure3 numerical output: {key}")
            from .fit import DIAGNOSTIC_COLUMNS, PREDICTION_COLUMNS

            return pd.DataFrame(
                columns=DIAGNOSTIC_COLUMNS
                if key.endswith("fit_diagnostics")
                else PREDICTION_COLUMNS
            )
        return pd.concat(parts, ignore_index=True)

    figure3 = assemble_figure3(
        read_table(manifest, "figure3/cases"),
        read_table(manifest, "figure3/systems"),
        read_table(manifest, "figure3/query_coordinates"),
        {
            mode: read_table(manifest, f"figure3/{mode}/query_truth")
            for mode in OBSERVATION_MODES
        },
        {
            mode: read_table(manifest, f"figure3/{mode}/evaluator_truth")
            for mode in OBSERVATION_MODES
        },
        {mode: collected(f"figure3/{mode}/predictions") for mode in OBSERVATION_MODES},
        {
            mode: collected(f"figure3/{mode}/fit_diagnostics")
            for mode in OBSERVATION_MODES
        },
        report / "figure3",
        split_manifest=read_table(manifest, "figure3/split_manifest"),
        visible_pure_by_mode={
            mode: read_table(manifest, f"figure3/{mode}/visible_pure")
            for mode in OBSERVATION_MODES
        },
        binary_support_by_mode={
            mode: read_table(manifest, f"figure3/{mode}/binary_support")
            for mode in OBSERVATION_MODES
        },
    )
    transfer = validate_interaction_transfer(settings.get("interaction_transfer"))
    if transfer is not None:
        path = report / "figure3" / "interaction_transfer.csv"
        pd.DataFrame([transfer]).to_csv(path, index=False)
        figure3["interaction_transfer"] = path
    primaries = (
        "few_shot_predictions",
        "learning_curve",
        "learning_curve_summary",
        "example_curves",
        "example_points",
        "example_predictions",
    )
    artifacts = {
        name: {"path": figure2[name], "companions": {}}
        for name in primaries
        if name in figure2
    }
    for name, path in figure2.items():
        if name in primaries:
            continue
        parent = (
            "example_predictions"
            if name in {"example_unavailable", "example_coordinates"}
            else "learning_curve"
            if name
            in {"learning_curve_points", "learning_curve_coverage", "revealed_support"}
            else "few_shot_predictions"
        )
        artifacts[parent]["companions"][name] = path
    return {
        "reporting_dir": str(report),
        "assembler_source_files": assembler_source_files,
        "figure2": figure2,
        "figure3": {name: str(path) for name, path in figure3.items()},
        "artifacts": artifacts,
        "mixture_learning_reports": str(report / "figure3"),
    }
