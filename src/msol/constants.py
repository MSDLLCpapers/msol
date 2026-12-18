"""Shared constants for the Jouyban-Acree solubility experiments.

Single source of truth for the values that used to be duplicated across scripts
and modules (column names, endpoint names, the concave-filter strength, the
experiment/split config, AutoGluon settings, and the data / Fusion-Cycle paths).
Modules and scripts import from here rather than redefining literals.
"""

from pathlib import Path

# --- Log transform ------------------------------------------------------------
# Clip concentrations (mol/L) to this floor before log10 to avoid log(0).
# Historical note: previously 1e-10 for MAPE, 1e-5 for model transforms; unified
# to 1e-4 on 2026-03-04, then lowered to 1e-8 on 2026-07-22 so genuine
# low-solubility measurements are no longer clipped.
LOG_CONCENTRATION_CUTOFF = 1e-8  # mol/L (10 pM)

# --- Column names (benchmark_data.csv / SolubilityModel defaults) -------------
SOLUTE_COLUMN = "solute_smiles"
SOLVENT_SYSTEM_COLUMN = "solvent_system"
SOLVENT_SMILES_COLUMNS = ("solvent_smiles_1", "solvent_smiles_2")
MOLE_FRACTION_COLUMNS = ("mole_fraction_1", "mole_fraction_2")
VOLUME_FRACTION_COLUMNS = ("volume_fraction_1", "volume_fraction_2")
WEIGHT_FRACTION_COLUMNS = ("weight_fraction_1", "weight_fraction_2")

# Default fraction representation for MSol curve fitting and prediction.
# Allowed options: "volume", "weight", "mole".
FRACTION_TYPE = "volume"
FRACTION_COLUMNS = VOLUME_FRACTION_COLUMNS

TEMPERATURE_COLUMN = "temperature_K"
CONCENTRATION_COLUMN = "concentration (mol/L solvent)"

# List forms (some sklearn / script call sites want lists, not tuples).
SOLVENT_COLUMNS = list(SOLVENT_SMILES_COLUMNS)
MOLE_FRACTION_COLUMNS_LIST = list(MOLE_FRACTION_COLUMNS)
VOLUME_FRACTION_COLUMNS_LIST = list(VOLUME_FRACTION_COLUMNS)
WEIGHT_FRACTION_COLUMNS_LIST = list(WEIGHT_FRACTION_COLUMNS)
FRACTION_COLUMNS_LIST = list(FRACTION_COLUMNS)

# Pure-solvent endpoint columns MSol reads to reconstruct a curve.
# ``_FIT`` are the JA-fit endpoints; ``_SRC`` are the source-populated endpoints
# (experimental / Fusion-Cycle / reference-ensemble) written by populate_endpoints.
ENDPOINT_COLUMNS_FIT = ("logS1_fit", "logS2_fit")
ENDPOINT_COLUMNS_SRC = ("logS1_src", "logS2_src")

# --- Curve-fitting / algorithmic ----------------------------------------------
MIN_CURVE_POINTS = 3
# JA endpoint bound: the fitted pure-solvent endpoints (logS1/logS2) are constrained
# to the curve's own measured log-solubility range widened by this many log10 units.
# Curves whose measured compositions never reach a pure solvent extrapolate the
# endpoints; an unbounded curve_fit can then drive them to ~1e5 log10 units (nonsense
# that detonates downstream endpoint transfer / reconstruction). A 3-log10 margin caps
# the endpoints at the data +/- 3 with no measurable on-point RMSE cost (the J terms
# stay unbounded); set to inf to reproduce the historical unbounded fit.
ENDPOINT_FIT_MARGIN = 3.0
# The JA interaction terms J0/J1/J2 are fit unbounded by default, so under-determined
# curves (few points, interior-only composition) let them absorb noise into large
# magnitudes (observed |J1| up to ~197) that the downstream regressor cannot learn --
# pure label noise that dominates the J-parity RMSE. Symmetric bound |J*| <= J_FIT_BOUND
# caps that noise; inf reproduces the historical unbounded fit. A one-off sweep
# (no longer in the pipeline) showed bounding is nearly free on the JA on-point fit
# (full-pool median RMSE 0.0086->0.0094 at bound 6) while sharply improving regressor
# learnability of the J targets (full-pool proxy J0 R^2 -0.10->+0.13, J1 R^2 0.02->0.31);
# 6 keeps most of that gain without clipping genuine strong-synergy curvature.
J_FIT_BOUND = 6.0
# "Concave down" / clean filter strength: keep a curve when |J0| >= factor*|J1|.
CONCAVE_FACTOR = 3.0
# Shape-based "good curve" criterion (alternative to the concave/J filter): keep a
# binary curve when every intermediate-composition solubility stays at/above the
# lower (weaker) pure-solvent endpoint, within this many log10 units of tolerance.
SHAPE_ENDPOINT_TOLERANCE = 0.05
SHAPE_FILTER_TOLERANCE = 0.05
# Numeric slack for treating a composition as a *true* pure solvent (f1 == 0 or
# f1 == 1) when identifying curve endpoints for the shape filter.
PURE_ENDPOINT_TOLERANCE = 1e-9
# Composition-reversal criterion: a binary curve is flagged "reversed" when its
# interior logS-vs-f1 trend runs *opposite* to its pure-endpoint gap. Both a slope
# magnitude and an endpoint-gap magnitude (log10 units) must exceed these floors, so
# near-flat curves and near-equal endpoints are never flagged (they cannot be
# meaningfully "reversed").
REVERSAL_SLOPE_TOLERANCE = 0.5
REVERSAL_ENDPOINT_GAP_MIN = 0.5
# Temperature window (K) for the shape-filter snapshot build (0-120 degC).
SHAPE_TEMPERATURE_RANGE_K = (273.15, 393.15)
# Multi-temperature training: a "curve" (one isothermal JA fit) is one
# (solute, solvent_system) at one temperature bin. Measured temperatures are
# rounded to the nearest TEMPERATURE_BIN_K to define the isotherm / group key and
# the per-curve temperature feature (collapses sub-degree setpoint jitter while
# keeping distinct setpoints apart).
TEMPERATURE_BIN_K = 5.0
# (Legacy) synergy label = relative deviation from a least-squares log-linear fit
# >= this. Superseded by the endpoint-relative definition below; kept for reference.
REL_DEVIATION_THRESHOLD = 0.2
# Synergy label: a curve is synergistic when its largest interior-composition
# log-solubility exceeds the larger (stronger) pure-solvent endpoint by at least this
# many log10 units. 0.06 corresponds to a roughly 15% concentration increase and
# suppresses visually/model-noise-level positive curvature.
SYNERGY_TOLERANCE = 0.06
# Composition grid step for reconstructed overlay lines.
GRID_STEP = 0.1
# Anchoring filter: drop held-out curves whose measured composition never nears a
# pure solvent (min f1 > LO or max f1 < HI). For zero-shot, this is disabled by default
# so models are evaluated on all experimental curves.
ANCHOR_FILTER = False
ANCHOR_LO = 0.2
ANCHOR_HI = 0.8

# --- Experiment / split config ------------------------------------------------
TEMPERATURE = 298.15  # K; fold curves are filtered to this +/- 1 K.
SOURCES = ["allen", "proprietary_hte", "etc", "mixture_sol_db", "bigsol_v2_clean"]
TEST_FRACTION = 0.25  # solute-grouped held-out fraction
RANDOM_STATE = 100
# Source whose solutes are forced test-only in every CV fold (never trained on): the
# real target distribution, so it is always held out and scored zero-shot.
TEST_ONLY_SOURCE = "proprietary_hte"
# Zero-shot 5x5 cross-validation: 5 seeds x 5 shuffled GroupKFold folds over solutes
# (whole held-out solutes -> zero-shot). 25 test partitions drive the model comparison.
CV_SEEDS = [100, 200, 300, 400, 500]
CV_N_FOLDS = 5
# The single CV fold whose curves the overlay plots are drawn for.
OVERLAY_SEED = 100
OVERLAY_FOLD = 0

# --- Few-shot / per-compound comparison (scripts/05_few_shot_comparison.py) ----
# A parallel track to the zero-shot CV above: the semi-empirical models (UNIFAC,
# Lovette), the loaded-J-model MSol-FS, and the Fusion-Cycle mixture reference-ensemble
# fit/adapt per solute. The CURRENT split is "pure vs binary": all of a solute's
# measured PURE-solvent solubilities are the support (fit) set and all of its binary
# curves are the query (held-out) set -- deterministic, so the resampling unit is the
# solute itself (no fs_seed). See scripts/05_few_shot_comparison.py.
#
FS_MIN_QUERY_SYSTEMS = 1
# Few-shot comparison model order + display labels (mirrors the zero-shot chart).
FS_MODEL_ORDER = ["MSol-FS", "Fusion Cycle Ref-Ens", "UNIFAC", "Lovette"]
# AutoGluonEndpoint support-anchoring: minimum number of a solute's support pure-endpoint
# observations required before a per-solute offset (median measured - AutoGluon residual)
# is applied by its set_support; solutes with fewer fall back to the raw zero-shot
# AutoGluon endpoint (offset 0). One support point already gives an unbiased offset.
ANCHORED_AG_MIN_SUPPORT_OBS = 1

# --- AutoGluon ----------------------------------------------------------------
AG_TIME_LIMIT = 300  # seconds per J target
AG_PRESETS = "best_quality"
AG_VERBOSITY = 1
# GPUs per AutoGluon `.fit()` call (passed as `ag_args_fit={"num_gpus": ...}`), so GPU
# neural-net backends (NN_TORCH/FASTAI) train on GPU. 0 = CPU-only (unchanged local
# default); set >0 only on GPU compute (e.g. a Databricks AIR job on an A10G).
AG_NUM_GPUS = 0
# CPU cores per AutoGluon `.fit()` call (passed as both the top-level `num_cpus` and
# `ag_args_fit={"num_cpus": ...}`). None = AutoGluon's own default (all available
# cores) -- cap this on a shared/local machine to avoid saturating it.
AG_NUM_CPUS = None
# Also feed the pure-solvent endpoints in as features to the J regressors.
USE_ENDPOINTS_AS_FEATURES = True

# --- MSol production configuration (shared by scripts 01 and 06) --------------
# Single source of truth for the tuned MSol pipeline so the training script and
# the filter/training ablation reconstruct curves identically (06's clean / A=3
# point measures the same MSol as 01). Any populate_endpoints source is accepted:
# fitted | experimental | fusion_cycle | fc_reference_ensemble | autogluon.
TRAIN_ENDPOINT_SOURCE = "experimental"  # measured pure-solvent endpoints for training
# Zero-shot test endpoints from an AutoGluon regressor trained per fold on the train
# solutes' pure-solvent measurements (a "Direct, pure-solvent-only" model). It is
# ~2x more accurate than the Fusion-Cycle endpoints and needs no FC server or bias
# offset; pass --test-endpoint-source fusion_cycle to fall back to Fusion-Cycle.
TEST_ENDPOINT_SOURCE = "autogluon"
# Leakage-safe bias correction for FC test endpoints. FC over-predicts pure-solvent
# log-solubility by ~+1.1 log10 units, propagated undamped into every test point; a
# train-solute-only offset is subtracted from the held-out FC endpoints. Applied only
# to the FC sources (the AutoGluon source is trained on measured data, no offset).
#   "none"     -- raw endpoints.
#   "constant" -- subtract the median train (FC - measured) offset.
TEST_ENDPOINT_CALIBRATION = "constant"
# Training concave-filter strength: keep training curves with |J0| >= A*|J1|.
TRAIN_FILTER_A = 3.0
# Multiplicative shrinkage on predicted J0/J1 toward 0 (log-linear mixing); <1
# pulls curves toward the ideal-mixing straight line.
J_SHRINKAGE = 1.0
# Extra shrinkage on J1 only (on top of J_SHRINKAGE); damps the noisy asymmetry term.
J1_SHRINKAGE = 1.0
# Experiment: also fit + predict the next Jouyban-Acree term J2 (coefficient of
# f1*f2*(f1-f2)^2). Off by default so the baseline is the 4-parameter (J0,J1) model
# and the concave gate is unchanged; enable per-run with `01 --use-j2`.
USE_J2 = False
# Extra shrinkage on J2 only (on top of J_SHRINKAGE); the higher-order curvature term
# is the noisiest, so it is damped like J1.
J2_SHRINKAGE = 0.4
# Soft-threshold dead-zone on predicted J0/J1: collapse borderline-small interaction
# terms to a clean log-linear curve (cuts false-positive synergy calls). 0 disables.
J_DEADZONE = 0.1
# Production MSol is classifier-free: retain the flat J deadzone without fitting
# a synergy head. Explicit non-unit boosts remain available for historical runs.
SYNERGY_BOOST = 1.0
# Supervised descriptor prune: drop RDKit descriptor columns whose |Spearman| vs
# J0/J1 falls below this on the training curves (0 = keep all).
DESCRIPTOR_CORR_THRESHOLD = 0.15
# Optional per-solute predicted-feature CSV joined onto the J0/J1 regressors, and a
# curated subset of its columns (lipophilicity / polarity / permeability + direct
# predicted aqueous-solubility readouts -- the most solubility-relevant).
SOLUTE_FEATURE_PATH = "data/05_model_input/msol_unique_solutes_pred.csv"
SOLUTE_FEATURE_COLUMNS = (
    "LogD_HPLC_pH_2_0(None)",
    "LogD_HPLC_pH_7_0(None)",
    "EPSA(None)",
    "BCRP_EFFLUX_100nM(BA:AB efflux ratio)",
)

# --- Data / output paths ------------------------------------------------------
MODEL_INPUT_DIR = Path("data/05_model_input")
MODEL_OUTPUT_DIR = Path("data/07_model_output")
REPORTING_DIR = Path("data/08_reporting")
# Per-CV-fold saved MSol J-models (script 01 persists one dir per (seed, fold);
# the few-shot track in script 06 reloads them instead of refitting the J
# regressors). Sub-dir per fold: ``msol_cv_models/seed{seed}_fold{fold}/``.
MSOL_CV_MODELS_DIR = MODEL_OUTPUT_DIR / "msol_cv_models"
# Per-CV-fold saved AutoGluon-Direct predictors (script 02 persists one dir per
# (seed, fold), mirroring MSOL_CV_MODELS_DIR, so later additions to the snapshot
# (e.g. a new test-only source) can be scored without refitting Direct).
# Sub-dir per fold: ``direct_cv_models/seed{seed}_fold{fold}/``.
DIRECT_CV_MODELS_DIR = MODEL_OUTPUT_DIR / "direct_cv_models"
SNAPSHOT_PATH = MODEL_INPUT_DIR / "benchmark_snapshot.csv"
# Vendored raw source data (git-ignored, distributed separately). The snapshot
# builder (scripts/00_export_snapshot.py -> msol.preprocess) reads from here.
RAW_DATA_DIR = Path("data/01_raw")
# Vendored Hansen-parameter table the Lovette model maps solvent SMILES against
# (packaged sibling data, read at runtime like densities.csv / solvent_data.csv).
LOVETTE_SOLVENT_PARAMS_PATH = str(
    Path(__file__).parent / "data" / "solvent_parameters.csv"
)

# --- Snapshot build (msol.preprocess) -----------------------------------------
# Extra snapshot columns beyond the standard measurement columns. ``dset``/``fold``
# are vestigial (the CV re-derives folds from solutes) but kept so the snapshot
# schema is a drop-in match for the historical one.
SOLVATION_COLUMNS = ("g_solv_kcal_per_mol", "h_solv_kcal_per_mol")
# Third solvent slot: msol only models binary systems, but the schema carries the
# column so pure/binary rows round-trip. Always empty in practice at 298 K.
SOLVENT_SMILES_COLUMNS_3 = (
    "solvent_smiles_1",
    "solvent_smiles_2",
    "solvent_smiles_3",
)
MOLE_FRACTION_COLUMNS_3 = ("mole_fraction_1", "mole_fraction_2", "mole_fraction_3")
# Columns a snapshot row is deduplicated on (the same key used when the benchmark snapshot is built).
DEDUP_COLUMNS = [
    SOLUTE_COLUMN,
    SOLVENT_SYSTEM_COLUMN,
    *MOLE_FRACTION_COLUMNS_3,
    TEMPERATURE_COLUMN,
    "fully_dissolved",
    CONCENTRATION_COLUMN,
    *SOLVATION_COLUMNS,
]
# Final snapshot column order (18 columns, matches the historical snapshot).
SNAPSHOT_COLUMNS = [
    "source",
    SOLUTE_COLUMN,
    SOLVENT_SYSTEM_COLUMN,
    *SOLVENT_SMILES_COLUMNS_3,
    *MOLE_FRACTION_COLUMNS_3,
    TEMPERATURE_COLUMN,
    "fully_dissolved",
    CONCENTRATION_COLUMN,
    *SOLVATION_COLUMNS,
    "row_id",
    "dset",
    "fold",
]
# Upper g/L solubility bound applied to every source (saturated rows are exempt).
CONCENTRATION_RANGE_G_PER_LITRE = (None, 300.0)

# DOIs (matched against MixtureSolDB's ``Source`` column) whose measurements are
# dropped from the ``mixture_sol_db`` source builder before any unit conversion.
MIXTURE_SOL_DB_EXCLUDE_DOIS = ("10.1016/j.fluid.2016.12.012",)

# Per-source cleaning thresholds consumed by ``msol.preprocess.clean_source`` via the
# ``SourceSpec`` dataclass; only the fields that differ from the dataclass
# defaults are listed here.
SOURCE_SPECS = {
    "allen": {"min_data_per_solute": 1, "min_solvent_systems_per_solute": 2},
    "etc": {"min_data_per_solute": 1, "min_solvent_systems_per_solute": 2},
    "bigsol_v2_clean": {
        "min_data_per_solute": 1,
        "min_solvent_systems_per_solute": 1,
    },
    "mixture_sol_db": {
        "min_data_per_solute": 1,
        "min_solvent_systems_per_solute": 1,
    },
}

# Literature solutes excluded from every source. Canonicalized on use inside
# ``clean_source``. Exclusions that apply only to unreleased sources are omitted.
EXCLUDE_SOLUTES = [
    "Cc1nc(CCl)nc2ccccc12",
    "O=C(O)c1ccccc1",
    "O=C(c1ccccc1)c1ccccc1",
    "NC(=O)c1cccnc1",
]

# --- Fusion-Cycle -------------------------------------------------------------
FUSION_CYCLE_URL = "http://localhost:9601/Fusion_Cycle"
FUSION_CYCLE_CACHE = str(MODEL_OUTPUT_DIR / "fusion_cycle_predictions.csv")
LN_GAMMA_CACHE_PATH = "data/fusion_cycle/ln_gamma_cache.csv"
# Local Fusion-Cycle checkout (imported as a library on a cache miss); overridable
# via the FUSION_CYCLE_REPO env var (see models.FusionCycle).
FUSION_CYCLE_REPO_DEFAULT = str(Path.home() / "code" / "Fusion-Cycle")
