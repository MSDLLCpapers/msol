"""Select and fit the real solvent-triangle example drawn in Figure 3a.

The schematic's two curve panels use one held-out solute from the tracked MSol
CV outputs (seed 100, lowest held-out fold per solute) for the measured
binary medians (``msol_cv_predictions.csv``). The priors are
the frozen Figure 3 production priors for the same solute and isotherm
(``inference-fold*/figure3/observed/priors.csv`` of the publication run):

* pure points are production's visible measured pure medians (Scenario A
  endpoint priors with SD 0.2); all three must be measured;
* "no J prior" is production Scenario A: measured-pure endpoint priors and the
  uninformative J prior N(0, 3^2)/N(0, 1.5^2) on every pair;
* "J prior" is production Scenario D: its endpoint priors and the frozen MSol
  J mean and SD on every pair, support pairs included.

Each candidate is a solute/isotherm with three measured pure solvents A, B and
C and all three binary pairs measured at >= 4 distinct interior fractions. A/B
and A/C are support; B/C is held out. Each view is one
``msol.tobit.fit_multi_system_map`` call restricted to the triangle. The
held-out pair has no support rows, so its J is the view's prior mean: zero
(log-linear between that view's fitted endpoints) without the MSol prior. The
production fits use every solvent of the solute at once; this triangle-only
refit is an illustration, not new benchmark evidence.

With ``--mask-100gl``, selection additionally requires a held-out exact value
above 100 g/L. The illustration uses frozen ``masked_100gL`` priors, caps binary
support values at the bound, and passes original pure-bound row IDs to the Tobit
likelihood. Measured pure values are no longer exact endpoint priors when masked.
Original query values are retained only for evaluation; the plotting table shows
their visible bounds. Default execution retains the observed illustration.

Editorial selection: among candidates whose held-out measured interior maximum
exceeds the stronger measured pure endpoint by > 0.06 log10 and whose J-prior
held-out log-RMSE is <= 0.1, take the largest enhancement (ties: lower J-prior
RMSE, then solute/solvent identifiers). This picks a clearly synergistic,
well-predicted system to illustrate the mechanism.

Run from the repository root:
    uv run python paper/figures/tobit_schematic_example.py --mask-100gl
"""

from __future__ import annotations

import argparse
import ast
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from msol.jouyban_acree import temperature_bin
from msol.paper_workflow.provenance import sha256_file
from msol.tobit import fit_multi_system_map
from msol.utils import get_mw

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
EXAMPLE_CSV = OUTPUT_DIR / "tobit_schematic_example.csv"
EXAMPLE_JSON = OUTPUT_DIR / "tobit_schematic_example.json"
PREDICTIONS = Path("data/07_model_output/msol_cv_predictions.csv")
RUN = Path("data/07_model_output/mixture_learning/full-20261022-lab")
PRIORS = tuple(
    RUN / f"results/inference-fold{fold}/figure3/observed/priors.csv"
    for fold in range(5)
)
VIEWS = {"no_j_prior": "Scenario A", "j_prior": "Scenario D"}
SEED = 100
MIN_INTERIOR = 4
SYNERGY_THRESHOLD = 0.06
MAX_PRIOR_RMSE = 0.1
CURVE_POINTS = 121
SOLVENT_LABELS = {
    "CC(=O)OC(C)C": "IPAc",
    "C1CCOC1": "THF",
    "CC#N": "MeCN",
    "CO": "MeOH",
    "CCO": "EtOH",
    "CC(C)=O": "acetone",
    "CCOC(C)=O": "EtOAc",
    "COC(C)=O": "MeOAc",
    "CC1CCCO1": "2-MeTHF",
    "O": "water",
    "CC(O)CO": "propylene glycol",
}


def _pairs(series):
    return series.map(lambda value: tuple(ast.literal_eval(value)))


def load_cv(predictions_path=PREDICTIONS, seed=SEED):
    """Measured medians from one held-out fold per solute."""
    predictions = pd.read_csv(predictions_path)
    predictions = predictions.loc[predictions.seed.eq(seed)]
    fold = predictions.groupby("solute_smiles").fold.min().rename("chosen_fold")
    predictions = predictions.join(fold, on="solute_smiles")
    predictions = predictions.loc[predictions.fold.eq(predictions.chosen_fold)]
    keys = ["solute_smiles", "temperature_K", "solvent_system", "f1"]
    measured = (
        predictions.groupby(keys + ["measurement_type", "fold"], as_index=False)
        .logS_true.median()
        .rename(columns={"logS_true": "logS"})
    )
    binary = _pairs(
        measured.loc[measured.measurement_type.eq("binary"), "solvent_system"]
    )
    if not binary.map(lambda pair: len(pair) == 2 and pair[0] < pair[1]).all():
        raise ValueError("Binary solvent systems must be canonical sorted pairs")
    return measured


def load_priors(paths=PRIORS):
    """Production priors keyed by (solute, temperature, series)."""
    frame = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    frame = frame.loc[frame.series.isin(VIEWS.values())]
    keys = ["solute_smiles", "temperature_K", "series"]
    if frame.duplicated(keys).any():
        raise ValueError("Duplicate production priors for one solute/isotherm")
    priors = {}
    for row in frame.itertuples(index=False):
        interactions = {}
        for entry in json.loads(row.interaction_priors):
            pair = tuple(entry["solvents"])
            if list(pair) != sorted(pair):
                raise ValueError("Production J priors must use sorted solvent pairs")
            interactions[pair] = (tuple(entry["mean"]), tuple(entry["sd"]))
        priors[row.solute_smiles, float(row.temperature_K), row.series] = dict(
            endpoints={s: tuple(v) for s, v in json.loads(row.endpoint_priors).items()},
            interactions=interactions,
            owner=(int(row.owner_seed), int(row.owner_fold)),
        )
    return priors


def _frame(pair_rows, pair):
    return pd.DataFrame(
        dict(
            solvent_smiles_1=pair[0],
            solvent_smiles_2=pair[1],
            f1=pair_rows.f1.to_numpy(float),
            logS=pair_rows.logS.to_numpy(float),
            fully_dissolved=False,
        )
    )


def measured_pure(priors, solute, temperature):
    """Production visible pure medians: Scenario A endpoints with SD 0.2."""
    prior = priors.get((solute, float(temperature), VIEWS["no_j_prior"]))
    if prior is None:
        return {}
    return {
        s: mean for s, (mean, sd) in prior["endpoints"].items() if np.isclose(sd, 0.2)
    }


def view_priors(priors, solute, temperature, triangle, pairs):
    """Each view's production priors restricted to the triangle, or None."""
    views = {}
    for name, series in VIEWS.items():
        prior = priors.get((solute, float(temperature), series))
        if prior is None or not set(triangle) <= set(prior["endpoints"]):
            return None
        if not set(pairs) <= set(prior["interactions"]):
            return None
        views[name] = (
            {s: prior["endpoints"][s] for s in triangle},
            {pair: prior["interactions"][pair] for pair in pairs},
        )
    return views


def fit_triangle(binaries, held, views, *, limit=None, pure_lower_bounds=None):
    """Fit both prior views on the two support pairs and predict ``held``."""
    support = pd.concat(
        [_frame(rows, pair) for pair, rows in binaries.items() if pair != held],
        ignore_index=True,
    )
    query = _frame(binaries[held], held)
    if pure_lower_bounds is not None:
        support["row_id"] = [
            f"schematic-support-median-{i}" for i in range(len(support))
        ]
    if limit is not None:
        support["fully_dissolved"] = support.logS.gt(limit)
        support["logS"] = support.logS.clip(upper=limit)
    fits = {}
    for name, (endpoints, interactions) in views.items():
        prediction, diagnostics = fit_multi_system_map(
            support, query, endpoints, interactions, pure_lower_bounds=pure_lower_bounds
        )
        if not diagnostics["success"]:
            return None
        held_j = next(
            (row["J0"], row["J1"])
            for row in diagnostics["interactions"]
            if (row["solvent_smiles_1"], row["solvent_smiles_2"]) == held
        )
        if not np.allclose(held_j, interactions[held][0], atol=1e-6):
            raise ValueError("Held-out J moved from its prior mean without support")
        fits[name] = (prediction, diagnostics)
    return support, query, fits


def candidates(measured, priors):
    rows = []
    binary = measured.loc[measured.measurement_type.eq("binary")]
    binary = binary.assign(pair=_pairs(binary.solvent_system))
    for (solute, temperature), group in binary.groupby(
        ["solute_smiles", "temperature_K"], sort=True
    ):
        pairs = {
            pair: rows_
            for pair, rows_ in group.groupby("pair", sort=True)
            if rows_.loc[rows_.f1.between(0, 1, inclusive="neither"), "f1"].nunique()
            >= MIN_INTERIOR
        }
        pure_medians = measured_pure(priors, solute, temperature)
        solvents = sorted({s for pair in pairs for s in pair})
        for triangle in itertools.combinations(solvents, 3):
            members = {p: r for p, r in pairs.items() if set(p) <= set(triangle)}
            if len(members) != 3 or not set(triangle) <= set(pure_medians):
                continue
            for held in members:
                views = view_priors(priors, solute, temperature, triangle, members)
                if views is None:
                    continue
                fitted = fit_triangle(members, held, views)
                if fitted is None:
                    continue
                _, query, fits = fitted
                truth = query.logS.to_numpy(float)
                rmse = {
                    name: float(np.sqrt(np.mean((pred - truth) ** 2)))
                    for name, (pred, _) in fits.items()
                }
                rows.append(
                    dict(
                        solute_smiles=solute,
                        temperature_K=float(temperature),
                        fold=int(group.fold.iloc[0]),
                        triangle=triangle,
                        held_out=held,
                        pure_endpoints=tuple(pure_medians[s] for s in held),
                        enhancement=float(
                            truth.max() - max(pure_medians[s] for s in held)
                        ),
                        rmse_no_j_prior=rmse["no_j_prior"],
                        rmse_j_prior=rmse["j_prior"],
                    )
                )
    return pd.DataFrame(rows)


def select(candidate_frame, *, require_maskable=False):
    eligible = candidate_frame.loc[
        candidate_frame.enhancement.gt(SYNERGY_THRESHOLD)
        & candidate_frame.rmse_j_prior.le(MAX_PRIOR_RMSE)
    ].copy()
    if require_maskable:
        eligible = eligible.loc[
            eligible.apply(
                lambda row: (
                    10 ** (row.enhancement + max(row.pure_endpoints))
                    * get_mw(row.solute_smiles)
                    > 100
                ),
                axis=1,
            )
        ]
    if eligible.empty:
        raise ValueError("No eligible solvent triangle for the Figure 3a example")
    eligible["_key"] = eligible.solute_smiles + eligible.triangle.map(str)
    eligible["_key"] += eligible.held_out.map(str)
    chosen = eligible.sort_values(
        ["enhancement", "rmse_j_prior", "_key"], ascending=[False, True, True]
    ).iloc[0]
    return chosen.drop("_key")


def _ja(f, first, second, j0, j1):
    """JA log-solubility with ``f`` the fraction of ``first``."""
    return f * first + (1 - f) * second + f * (1 - f) * (j0 + j1 * (2 * f - 1))


def build(measured, priors, chosen, *, masked_priors=None, snapshot=None):
    """Tidy plotting table for the chosen example in A/B/C roles."""
    solute, temperature = chosen.solute_smiles, chosen.temperature_K
    held = tuple(chosen.held_out)
    (a,) = set(chosen.triangle) - set(held)
    b, c = held
    roles = {a: "A", b: "B", c: "C"}
    rows = measured.loc[
        measured.solute_smiles.eq(solute) & measured.temperature_K.eq(temperature)
    ]
    pure = measured_pure(priors, solute, temperature)
    binary_rows = rows.loc[rows.measurement_type.eq("binary")]
    binaries = {
        pair: group
        for pair, group in binary_rows.groupby(_pairs(binary_rows.solvent_system))
        if set(pair) <= set(chosen.triangle)
    }
    views = view_priors(priors, solute, temperature, chosen.triangle, binaries)
    limit = None
    bounds = None
    if masked_priors is not None:
        if snapshot is None:
            raise ValueError("Masked illustration requires original pure-bound rows")
        limit = float(np.log10(100 / get_mw(solute)))
        views = view_priors(
            masked_priors, solute, temperature, chosen.triangle, binaries
        )
        bounds = snapshot.loc[
            snapshot.solute_smiles.eq(solute)
            & (temperature_bin(snapshot.temperature_K) == temperature)
            & snapshot.solvent_smiles_1.isin(chosen.triangle)
            & snapshot.solvent_smiles_2.isna()
            & snapshot["concentration (mol/L solvent)"].gt(100 / get_mw(solute)),
            ["row_id", "solvent_smiles_1"],
        ].copy()
        bounds["logS"] = limit
    result = fit_triangle(binaries, held, views, limit=limit, pure_lower_bounds=bounds)
    if result is None:
        raise ValueError("Selected triangle MAP fit failed")
    _, _, fits = result
    records = []

    def add(kind, series, x_solvent, other, f, values):
        for fraction, value in zip(np.atleast_1d(f), np.atleast_1d(values)):
            records.append(
                dict(
                    kind=kind,
                    series=series,
                    pair="/".join(sorted((roles[x_solvent], roles[other]))),
                    x_role=roles[x_solvent],
                    x_fraction=float(fraction),
                    logS=float(
                        min(value, limit)
                        if limit is not None and series == "measured"
                        else value
                    ),
                    original_logS=float(value),
                    fully_dissolved=bool(
                        limit is not None and series == "measured" and value > limit
                    ),
                )
            )

    grid_f = np.linspace(0, 1, CURVE_POINTS)
    fitted = {}
    for name, (_, diagnostics) in fits.items():
        fitted[name] = dict(
            endpoints=diagnostics["endpoints"],
            J={
                (row["solvent_smiles_1"], row["solvent_smiles_2"]): (
                    row["J0"],
                    row["J1"],
                )
                for row in diagnostics["interactions"]
            },
        )
    for pair, group in binaries.items():
        x_solvent = a if a in pair else c
        other = next(s for s in pair if s != x_solvent)
        fraction = group.f1.to_numpy(float)
        fraction = fraction if pair[0] == x_solvent else 1 - fraction
        kind = "query" if pair == held else "support"
        add(kind, "measured", x_solvent, other, fraction, group.logS)
        first, second = pair
        f_x = grid_f if first == x_solvent else 1 - grid_f
        for name, fit in fitted.items():
            endpoints = fit["endpoints"]
            curve = _ja(grid_f, endpoints[first], endpoints[second], *fit["J"][pair])
            add("curve", name, x_solvent, other, f_x, curve)
    for solvent in (a, b, c):
        records.append(
            dict(
                kind="pure",
                series="measured",
                pair=roles[solvent],
                x_role=roles[solvent],
                x_fraction=1.0,
                logS=float(
                    min(pure[solvent], limit) if limit is not None else pure[solvent]
                ),
                original_logS=float(pure[solvent]),
                fully_dissolved=bool(limit is not None and pure[solvent] > limit),
            )
        )
    table = pd.DataFrame(records).sort_values(
        ["kind", "series", "pair", "x_fraction"], kind="stable", ignore_index=True
    )

    def pair_label(pair):
        return "/".join(sorted(roles[s] for s in pair))

    owner = priors[solute, float(temperature), VIEWS["j_prior"]]["owner"]
    metadata = dict(
        selection=__doc__.split("Editorial selection:")[1].split("\n\n")[0].strip(),
        seed=SEED,
        fold=int(chosen.fold),
        production_prior_owner={"seed": owner[0], "fold": owner[1]},
        solute_smiles=solute,
        temperature_K=float(temperature),
        solvents={"A": a, "B": b, "C": c},
        solvent_labels={
            role: SOLVENT_LABELS.get(s, s) for role, s in (("A", a), ("B", b), ("C", c))
        },
        held_out=pair_label(held),
        observation_mode="masked_100gL" if limit is not None else "observed",
        masking_limit_log10=limit,
        enhancement_log10=float(chosen.enhancement),
        rmse_log10={
            name: float(
                np.sqrt(
                    np.mean((prediction - binaries[held].logS.to_numpy(float)) ** 2)
                )
            )
            for name, (prediction, _) in fits.items()
        },
        priors={
            name: dict(
                series=VIEWS[name],
                endpoints={roles[s]: list(v) for s, v in endpoints.items()},
                J={
                    pair_label(pair): dict(mean=list(m), sd=list(sd))
                    for pair, (m, sd) in interactions.items()
                },
            )
            for name, (endpoints, interactions) in views.items()
        },
        fitted={
            name: dict(
                endpoints={roles[s]: float(v) for s, v in fit["endpoints"].items()},
                J={pair_label(pair): list(v) for pair, v in fit["J"].items()},
            )
            for name, fit in fitted.items()
        },
        fit=dict(
            sigma_obs=0.2,
            n_support=int(fits["j_prior"][1]["n_support"]),
            n_query=int(fits["j_prior"][1]["n_query"]),
            n_pure_lower_bounds=int(fits["j_prior"][1]["n_pure_lower_bounds"]),
        ),
    )
    if limit is not None:
        metadata["selection"] += (
            " Additionally require at least one held-out exact measurement >100 g/L; "
            "selection thresholds use the observed fit before masking."
        )
    return table, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection",
        type=Path,
        help="Pinned example JSON; skip outcome-ranked selection.",
    )
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--priors", type=Path, nargs="+", default=list(PRIORS))
    parser.add_argument("--output-csv", type=Path, default=EXAMPLE_CSV)
    parser.add_argument("--output-json", type=Path, default=EXAMPLE_JSON)
    parser.add_argument("--mask-100gl", action="store_true")
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=Path(
            "data/07_model_output/paper_readiness/measurement_only/benchmark_snapshot.csv"
        ),
    )
    args = parser.parse_args()
    measured = load_cv(args.predictions)
    priors = load_priors(args.priors)
    if args.selection is None:
        candidate_frame = candidates(measured, priors)
        chosen = select(candidate_frame, require_maskable=args.mask_100gl)
    else:
        chosen = pd.Series(json.loads(args.selection.read_text()))
        selected = measured.loc[
            measured.solute_smiles.eq(chosen.solute_smiles)
            & measured.temperature_K.eq(chosen.temperature_K)
        ]
        if selected.empty or not selected.fold.eq(chosen.fold).all():
            raise ValueError(
                "Pinned example does not match the held-out prediction owner"
            )
    masked_paths = [
        path.parent.parent / "masked_100gL" / path.name for path in args.priors
    ]
    table, metadata = build(
        measured,
        priors,
        chosen,
        masked_priors=load_priors(masked_paths) if args.mask_100gl else None,
        snapshot=pd.read_csv(args.snapshot, low_memory=False)
        if args.mask_100gl
        else None,
    )
    if args.selection is None:
        metadata["n_candidates"] = len(candidate_frame)
    else:
        metadata["selection"] = "User-pinned illustration; no outcome-ranked selection"
        metadata["solute_name"] = str(chosen.solute_name)
        metadata["raw_temperature_K"] = float(chosen.raw_temperature_K)
    metadata["inputs"] = {
        str(path): sha256_file(path) for path in (args.predictions, *args.priors)
    }
    if args.selection is not None:
        metadata["inputs"][str(args.selection)] = sha256_file(args.selection)
    if args.mask_100gl:
        metadata["inputs"].update(
            {str(path): sha256_file(path) for path in (*masked_paths, args.snapshot)}
        )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_csv, index=False)
    args.output_json.write_text(json.dumps(metadata, indent=2) + "\n")
    print(args.output_csv)
    print(args.output_json)


if __name__ == "__main__":
    main()
