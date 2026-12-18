# MSol

MSol predicts solubility in binary solvent mixtures using the Jouyban-Acree
equation. It learns solvent interactions from molecular descriptors and
combines them with pure-solvent solubilities to predict mixture curves.

## Requirements

Use Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Run the commands below from the repository root.

## 1. Install

```bash
git clone https://github.com/MSDLLCpapers/msol.git
cd msol
uv sync --frozen
source .venv/bin/activate
```

For paper reproduction, see the environment profiles in `requirements/paper/`
and [Reproduce the paper](#reproduce-the-paper).
Some saved artifacts require additional training-time packages, such as
LightGBM; install the dependencies specified by the artifact's provenance.

### Alternative: security-patched installation (experimental)

For **macOS ARM64 with Python 3.12.8**, the following creates a separate
environment with the tested package versions, including patched PyArrow, Ray,
Torch, Lightning and Gunicorn. Use these commands **instead of** the standard
installation above, starting from a fresh clone without an existing `.venv`:

```bash
git clone https://github.com/MSDLLCpapers/msol.git
cd msol
uv venv --python 3.12.8 .venv
source .venv/bin/activate
uv pip install --python .venv/bin/python --no-deps --default-index https://pypi.org/simple -r requirements/security/macos-arm64-py312.txt
uv pip install --python .venv/bin/python --no-deps --default-index https://pypi.org/simple -e .
python -c "import pyarrow, ray, torch; print('PyArrow', pyarrow.__version__, 'Ray', ray.__version__, 'Torch', torch.__version__)"
```

This snapshot deliberately overrides declared dependency constraints:
AutoGluon 1.5.0 requires PyArrow below 21 and its Ray extra requires Ray below
2.53; MLflow requires Gunicorn below 27. `uv pip check` will report conflicts.
AutoGluon rejects the installed Ray version for its parallel integration and
may use sequential fitting instead. Ray is not needed for saved-model inference.

Existing MSol and Direct models produced identical predictions before and
after the upgrades. The MSol artifact lacked its synergy classifier; that path,
Fusion-Cycle checkpoints, Linux, CUDA, and Ray-integrated AutoGluon training
were not validated. Test your own artifacts and workflows. This environment is
not the paper's native-fitting environment, which requires SciPy 1.14.1.
These overrides do not change the separately pinned paper profiles.

Use the activated `python` directly. `uv sync`, ordinary `uv run`, or
dependency-resolution installs can replace the overrides; recreate this
environment if that happens.

## 2. Obtain model weights

The paper's trained models are published on Zenodo as one archive per
cross-validation cell (`msol-models-msol-seed{S}_fold{F}.tar.gz`, 1.9–3.5 GB
each). **Zenodo record: TBD.** Each cell was trained on about 80% of the
literature solutes; any cell can be used for prediction, and `seed100_fold0`
is the default. Download, verify, and unpack one cell:

```bash
python scripts/download_model.py --record RECORD_ID --dest artifacts/msol
```

`--cell seed200_fold3` selects another cell, and
`--archive msol-models-msol-seed100_fold0.tar.gz` unpacks an archive that was
already downloaded. The unpacked directory (about 9 GB) contains the MSol model
and its pure-solvent endpoint model. Loading requires the pinned AutoGluon 1.5.0
environment from `requirements/paper/baseline.txt` on Python 3.12. Load artifacts
only from trusted sources.

## Run predictions

### 1. Prepare prediction inputs

Create `requests.csv` with one prediction point per row:

```csv
solute_smiles,solvent_smiles_1,solvent_smiles_2,mole_fraction_1,temperature_K,logS1,logS2
CC(=O)Nc1ccc(O)cc1,CCO,O,0.25,298.15,-2.0,-1.0
```

This example uses illustrative pure-solvent endpoints. `logS1` and `logS2`
are the solubilities in **log10(mol/L)** for the corresponding solvents.
Temperature is in kelvin and defaults to 298.15 K.

**Composition convention:** the input field is named `mole_fraction_1` for
compatibility, but its value is passed directly to the model. Supply the
composition coordinate used to train the artifact: **volume fraction** for
the default MSol configuration. The other solvent's fraction is calculated
automatically.

For pure-solvent rows, supply `solute_smiles`, `solvent_smiles_1`, and the
pure-solvent value in `logS1`; leave `solvent_smiles_2` and `mole_fraction_1`
blank.

### 2. Run predictions

```bash
python scripts/predict.py \
  --model artifacts/msol \
  --input requests.csv \
  --output predictions.csv
```

The output contains one row per request, in the same order. Predictions are
available as `solubility_mol_L` and `logS_log10_mol_L`, alongside endpoint,
interaction-parameter, and solvent diagnostics. Keep the input CSV to identify
the requests; create the output's parent directory before running the command.

### Predict pure-solvent endpoints

To predict endpoints instead of supplying `logS1` and `logS2`, use a compatible
saved `AutoGluonEndpoint` artifact:

```bash
python scripts/predict.py \
  --model artifacts/msol \
  --endpoint-model artifacts/endpoint_autogluon \
  --input requests.csv \
  --output predictions.csv
```

Leave the endpoint fields blank for predictions that should use the endpoint
model. A nested `endpoint_autogluon/` directory is detected automatically;
explicitly supplied endpoints take precedence. Models trained with an external
solute-feature table need that table at its saved path or the
`--solute-features path/to/features.csv` option.

### Python API

```python
import pandas as pd
from msol import load_serving_model

model = load_serving_model("artifacts/msol")
predictions = model.predict(pd.read_csv("requests.csv"))
predictions.to_csv("predictions.csv", index=False)
```

Pass the endpoint artifact path as the second argument to `load_serving_model`
when using a separate endpoint model. Run `python scripts/predict.py --help`
for the complete command-line options.

## Reproduce the paper

The paper workflow rebuilds the benchmark, fits and evaluates models on shared
solute-held-out folds, and assembles the figures from validated artifacts.
Reproducing the published results requires the same authorized input data,
reference manifests, model assets, and scientific settings as the paper.
The paper's proprietary HTE measurements are not released. Literature-only inputs
therefore cannot fully reproduce the original mixed-source results.

Run all commands from the repository root. `scripts/paper.py` operates on the
local filesystem; it does not provision compute, install dependencies, or
submit jobs.

### 1. Prepare the environments and inputs

Use the installation above, then provision the appropriate profile for each
worker in a separate Python environment:

```bash
pip install . -r requirements/paper/baseline.txt
```

The other profiles are `fusion-cycle.txt`, `inference.txt`, and `native.txt`.
Use the native profile for mixture fitting, which requires SciPy 1.14.1.
Install dependencies before running workers. For mixture workers, set these
variables before starting Python:

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

Fusion-Cycle is a separate model. Its local backend requires a compatible
checkout and trained checkpoints, neither of which is included here; set
`FUSION_CYCLE_REPO` or pass the checkout path explicitly. The HTTP backend uses
`http://localhost:9601/Fusion_Cycle` by default and requires a separately
running compatible service.

Place the paper-matched raw inputs in `data/01_raw/`:

```text
allen_dataset_raw_solubility.csv
allen_dataset_raw_drugs.csv
allen_dataset_raw_solvents.csv
BigSolDBv2.0.csv
MixtureSolDB.csv
extracted_data_lovette.csv
lovette_compounds.json
solvent_data.csv
```

Stage the paper's solute-feature table, compound catalogue, measured example
curves and points, and accepted reference manifest at paths accessible to the
workers. Use the paper's frozen inputs and preserve their provenance for
comparisons to published results.

### 2. Preprocess the data

```bash
mkdir -p data/05_model_input
python scripts/00_export_snapshot.py --raw-dir data/01_raw
```

This builds the Allen, BigSolDB, MixtureSolDB, and Lovette-based sources,
writing `data/05_model_input/benchmark_snapshot.csv`, its `.intake.json`
sidecar, and the preprocessing figure. Raw input versions may differ from
those used for the paper, so a newly built snapshot is not necessarily
byte-identical to the paper's snapshot. Do not overwrite a frozen benchmark
when producing an analysis snapshot.

See `python scripts/00_export_snapshot.py --help` for source, temperature,
filter, and intake options.

### 3. Prepare and validate the paper inputs

Substitute paths for the staged paper inputs and Fusion-Cycle checkout:

```bash
python scripts/paper.py prepare --stage preflight \
  --manifest runs/paper/manifest.json --run-dir runs/paper \
  --snapshot data/05_model_input/benchmark_snapshot.csv \
  --intake data/05_model_input/benchmark_snapshot.intake.json \
  --features inputs/descriptors.csv --catalog inputs/catalog.csv \
  --example-curves inputs/example_curves.csv \
  --example-points inputs/example_points.csv \
  --fusion-cycle-repo /path/to/Fusion-Cycle
python scripts/paper.py plan --manifest runs/paper/manifest.json
python scripts/paper.py worker --stage preflight --manifest runs/paper/manifest.json
python scripts/paper.py assemble --stage preflight \
  --manifest runs/paper/manifest.json --output-dir runs/paper/reporting
```

Preflight checks the scientific inputs and records their identities. Use a
fresh run directory, retain the generated manifest and receipts, and follow the
dependencies shown by `plan`. A successful process exit does not replace
assembly validation.

### 4. Fit and evaluate the zero-shot models

To prepare a fresh baseline against an accepted paper reference:

```bash
python scripts/paper.py prepare --stage baseline \
  --reference-manifest inputs/reference_manifest.json \
  --manifest runs/baseline/manifest.json --run-dir runs/baseline
python scripts/paper.py plan --stage baseline --manifest runs/baseline/manifest.json
```

Save each planned work unit's parameter dictionary as a JSON file and run
every unit before assembly:

```bash
python scripts/paper.py worker --stage baseline \
  --manifest runs/baseline/manifest.json --parameters inputs/unit.json
python scripts/paper.py assemble --stage baseline \
  --manifest runs/baseline/manifest.json --output-dir runs/baseline/reporting
```

Use the same `prepare`, `plan`, `worker`, and `assemble` lifecycle for
Fusion-Cycle, endpoint ablation, JA coordinate diagnostics, and selected
examples, respecting the dependencies listed by `plan`; run
`python scripts/paper.py <command> --help` for stage-specific options. The
baseline reference binds the accepted inputs, fold membership, and scientific
settings; different inputs or settings require a new run identity.

#### Score saved models without a manifest

Scripts `01` and `02` can rescore held-out folds with existing models instead
of training. Each fold is read from `seed{seed}_fold{fold}/` under the given
directory; Direct folds also need `descriptor_pipeline.pkl`:

```bash
python scripts/01_train_msol.py --seeds 100 --folds 0 --no-anchor-filter \
  --no-save-models --skip-final-parity --no-fusion-cycle-grid \
  --evaluate-saved-models models/msol --output-dir runs/eval/msol
python scripts/02_train_direct.py --seeds 100 --folds 0 --no-anchor-filter \
  --no-save-models --evaluate-saved-models models/direct --output-dir runs/eval/direct
```

`04_compare_models.py --predictions-dir DIR --snapshot SNAPSHOT` computes the
paper's source-cohort zero-shot metrics from `msol_cv_predictions.csv`,
`direct_cv_predictions.csv` and, if present, `fusion_cycle_cv_predictions.csv`
without a publication manifest. Reports go to `--cohort-output-dir`.

### 5. Run the few-shot analyses and render

Once the required baseline and Fusion-Cycle artifacts are accepted, prepare a
fresh Figure 3/4 run from the completed parent manifest:

```bash
python scripts/05_few_shot_comparison.py prepare \
  --manifest runs/baseline/manifest.json --run-dir runs/few-shot
python scripts/05_few_shot_comparison.py plan \
  --manifest runs/few-shot/publication_manifest.json
python scripts/05_few_shot_comparison.py worker \
  --manifest runs/few-shot/publication_manifest.json --shard-id SHARD_FROM_PLAN
python scripts/05_few_shot_comparison.py assemble \
  --manifest runs/few-shot/publication_manifest.json --output-dir reports/few-shot
python scripts/05_few_shot_comparison.py render \
  --manifest runs/few-shot/publication_manifest.json --output-dir reports/few-shot
```

Run every shard in the plan before assembly, running inference shards before
their dependent fitting shards. Figure 3 varies pure-solvent support; Figure 4
varies whole binary-system support. Model-visible support is kept separate
from held-out evaluator truth. To render an already assembled
endpoint-learning summary without fitting:

```bash
python scripts/06_endpoint_learning_curve.py \
  --manifest runs/few-shot/publication_manifest.json --output-dir reports/endpoints
```

Assembly verifies receipts and table coverage. Rendering reads validated
artifacts without retraining or fetching data. Keep accepted manifests,
receipts, and source inventories unchanged; use a new derived manifest for a
new execution. When moving a frozen run, provide verified artifact paths and
companion bindings.

### 6. Descriptor examples

`scripts/07_synergy_descriptors.py` accepts `--example-solute-smiles` to select
example solutes from the input data. Provide explicit
examples or use `--skip-examples`. The script's help describes its other inputs
and optional model-dependent analyses.

### Figure scripts

Scripts in `paper/figures/` are named after the figure they render in the
paper:

| Script | Figure |
|---|---|
| `figure_2.py` | Figure 2, zero-shot solubility |
| `figure_3.py` | Figure 3, pure-solvent support (few-shot) |
| `figure_4.py` | Figure 4, whole binary-system learning curve (also the 100 g/L-censored SI figure) |
| `figure_5.py` (with `figure_5_*.py` helpers) | Figure 5, synergy drivers |
| `figure_s2.py` | Figure S2, volume- versus mole-fraction JA fits |
| `figure_s3_s4.py` | Figures S3 and S4, zero-shot and few-shot results by data source |

Figure 1 (conceptual) is drawn with a separate vector layout tool; its source
and the final PDF are in `paper/figures/conceptual_figure/` for reference.
Figure S1 (preprocessing waterfall) is rendered by `scripts/00_export_snapshot.py`.

### Figure colours

The figure code uses a blue and orange palette (`msol.plots.COLORS`). Colours
may differ from those in the published paper; the plotted data and conclusions
are reproducible.

## License and release status

MSD-owned code is licensed under Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). See
[LICENSES_THIRD_PARTY](LICENSES_THIRD_PARTY) for third-party terms and rights
information.
