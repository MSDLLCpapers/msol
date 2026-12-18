"""Scientific work units and dependencies, independent of execution backend."""

import argparse
import math

RETIRED_STAGES = {"few_shot", "learning_curve"}


def require_active_stage(stage):
    if stage in RETIRED_STAGES:
        raise ValueError(
            f"Legacy {stage} production is retired; prepare a fresh unified run "
            "with scripts/05_few_shot_comparison.py prepare. "
            "Existing accepted artifacts remain readable."
        )


STAGES = (
    "baseline",
    "fusion_cycle",
    "ja_units",
    "fc_examples",
    "endpoint_ablation",
    "few_shot",
    "msol_examples",
    "learning_curve",
    "selected_grid",
    "final",
)


DEPENDENCIES = {
    "baseline": ("preflight",),
    "fusion_cycle": ("preflight",),
    "ja_units": ("preflight",),
    "fc_examples": ("preflight",),
    "endpoint_ablation": ("baseline",),
    "few_shot": ("baseline", "fusion_cycle"),
    "msol_examples": ("baseline",),
    "learning_curve": ("few_shot",),
    "selected_grid": ("baseline", "fusion_cycle"),
    "final": STAGES[:-1],
}


ASSEMBLY = {
    "baseline": "zero_shot",
    "fusion_cycle": "fc",
    "ja_units": "ja_units",
    "endpoint_ablation": "endpoint_ablation",
    "few_shot": "few_shot",
    "learning_curve": "learning_curve",
    "final": "final",
}
_MODEL_TYPES = ("GBM", "RF", "XT")
_PROFILE_KEYS = {"model_types", "dynamic_stacking", "num_cpus", "time_limit"}


def validate_training_profile(value):
    """Return a fresh canonical profile; absence preserves historical behavior."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != _PROFILE_KEYS:
        raise ValueError(
            "AutoGluon training profile requires exactly model_types, dynamic_stacking, num_cpus, time_limit"
        )
    models = value["model_types"]
    if (
        not isinstance(models, list)
        or not models
        or any(model not in _MODEL_TYPES for model in models)
        or len(set(models)) != len(models)
    ):
        raise ValueError("AutoGluon model_types must be unique selections of GBM/RF/XT")
    if type(value["dynamic_stacking"]) is not bool:
        raise ValueError("AutoGluon dynamic_stacking must be boolean")
    for key in ("num_cpus", "time_limit"):
        if type(value[key]) is not int or value[key] <= 0:
            raise ValueError(f"AutoGluon {key} must be a positive integer")
    return {**value, "model_types": list(models)}


def training_profile_from_flags(
    ag_model_types=None,
    ag_dynamic_stacking=None,
    ag_num_cpus=None,
    ag_time_limit=None,
):
    values = (ag_model_types, ag_dynamic_stacking, ag_num_cpus, ag_time_limit)
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError("Explicit AutoGluon training requires all four profile flags")
    return validate_training_profile(
        dict(
            model_types=ag_model_types,
            dynamic_stacking=ag_dynamic_stacking,
            num_cpus=ag_num_cpus,
            time_limit=ag_time_limit,
        )
    )


def add_training_profile_arguments(parser):
    parser.add_argument("--ag-model-types", nargs="+", default=None)
    parser.add_argument(
        "--ag-dynamic-stacking", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--ag-num-cpus", type=int, default=None)
    parser.add_argument(
        "--ag-time-limit",
        type=int,
        default=None,
        help="Seconds per AutoGluon fit (each MSol head and endpoint separately)",
    )


def autogluon_fit_kwargs(profile, num_gpus=0):
    profile = validate_training_profile(profile)
    if profile is None:
        return {}
    if num_gpus != 0:
        raise ValueError("Explicit CPU training profile requires num_gpus=0")
    from autogluon.tabular.configs.hyperparameter_configs import (
        get_hyperparameter_config,
    )

    portfolio = get_hyperparameter_config("zeroshot")
    return dict(
        time_limit=profile["time_limit"],
        hyperparameters={
            family: portfolio[family] for family in profile["model_types"]
        },
        dynamic_stacking=profile["dynamic_stacking"],
        num_cpus=profile["num_cpus"],
        num_gpus=0,
        ag_args_fit={"num_cpus": profile["num_cpus"], "num_gpus": 0},
    )


def profile_training_settings(settings, profile):
    profile = validate_training_profile(profile)
    if profile is None:
        return settings
    resolved = dict(settings)
    resolved.update(
        ag_training=profile,
        ag_model_types=list(profile["model_types"]),
        dynamic_stacking=profile["dynamic_stacking"],
        ag_num_cpus=profile["num_cpus"],
        ag_num_gpus=0,
        ag_time_limit=profile["time_limit"],
    )
    return resolved


def validate_signed_training_profile(manifest, profile):
    profile = validate_training_profile(profile)
    signed = validate_training_profile(
        manifest.get("settings", {}).get("baseline", {}).get("ag_training")
    )
    if profile != signed:
        raise ValueError(
            "AutoGluon invocation profile differs from signed publication profile"
        )


def baseline_config(manifest) -> dict:
    """Resolve the signed baseline scope without changing historical defaults."""
    config = manifest["settings"].get("baseline")
    if config is None:
        return {"models": ["msol", "direct"], "sharding": "fold", "msol_overrides": {}}
    required = {"models", "sharding", "msol_overrides"}
    if (
        not isinstance(config, dict)
        or not required <= set(config)
        or set(config)
        - required
        - {"membership_policy", "ag_training", "rf_training", "job_timeout_seconds"}
    ):
        raise ValueError(
            "Baseline config requires models, sharding and msol_overrides; "
            "only optional membership_policy, ag_training, rf_training and job_timeout_seconds are supported"
        )
    models = config["models"]
    if (
        not isinstance(models, list)
        or not models
        or any(model not in ("msol", "direct") for model in models)
        or len(set(models)) != len(models)
    ):
        raise ValueError(
            "Baseline models must be nonempty unique selections of msol/direct"
        )
    if config["sharding"] not in ("fold", "cell"):
        raise ValueError("Baseline sharding must be fold or cell")
    overrides = config["msol_overrides"]
    if not isinstance(overrides, dict) or set(overrides) - {"synergy_boost"}:
        raise ValueError("Unknown MSol baseline overrides")
    if overrides and "msol" not in models:
        raise ValueError("MSol overrides require MSol selection")
    for value in overrides.values():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError("synergy_boost must be finite numeric")
    if config.get("membership_policy", "matched") not in ("matched", "recomputed"):
        raise ValueError("Baseline membership_policy must be matched or recomputed")
    resolved = {
        "models": list(models),
        "sharding": config["sharding"],
        "msol_overrides": dict(overrides),
    }
    if "membership_policy" in config:
        resolved["membership_policy"] = config["membership_policy"]
    if "ag_training" in config and "rf_training" in config:
        raise ValueError("Baseline ag_training and rf_training are mutually exclusive")
    if "job_timeout_seconds" in config and "rf_training" not in config:
        raise ValueError("Explicit baseline job_timeout_seconds requires rf_training")
    if "ag_training" in config:
        profile = validate_training_profile(config["ag_training"])
        if profile is None:
            raise ValueError(
                "Explicit baseline ag_training requires a complete profile"
            )
        if config["sharding"] != "cell":
            raise ValueError("Baseline ag_training requires singleton cell sharding")
        resolved["ag_training"] = profile
    if "rf_training" in config:
        from msol.random_forest import validate_rf_training

        profile = validate_rf_training(config["rf_training"])
        if profile is None:
            raise ValueError(
                "Explicit baseline rf_training requires a complete profile"
            )
        if config["sharding"] != "cell":
            raise ValueError("Baseline rf_training requires singleton cell sharding")
        if config.get("membership_policy", "matched") != "matched":
            raise ValueError(
                "Baseline rf_training requires matched reference memberships"
            )
        if "msol" in models and overrides.get("synergy_boost") != 1.0:
            raise ValueError(
                "Baseline rf_training requires classifier-off synergy_boost=1.0"
            )
        timeout = config.get("job_timeout_seconds")
        if type(timeout) is not int or timeout <= 0:
            raise ValueError(
                "Baseline rf_training requires explicit positive job_timeout_seconds"
            )
        resolved["rf_training"] = profile
        resolved["job_timeout_seconds"] = timeout
    return resolved


def baseline_job_timeout(manifest, parameters):
    """Use an explicit RF process deadline or the historical sum of AG fit budgets."""
    config = baseline_config(manifest)
    if "rf_training" in config:
        return config["job_timeout_seconds"]
    profile = config.get("ag_training")
    if profile is None:
        return None
    model = parameters["model"]
    if model == "direct":
        fits = 1
    elif model == "msol":
        cells = [
            entry
            for entry in manifest["folds"]
            if entry["seed"] == parameters["seeds"][0]
            and entry["fold"] == parameters["fold"]
        ]
        if len(cells) != 1:
            raise ValueError("MSol job timeout requires one signed seed/fold")
        settings = cells[0]["training_settings"]["msol"]
        fits = 3 + int(settings["use_j2"]) + int(settings["synergy_boost"] != 1.0)
    else:
        raise ValueError("Unknown baseline model")
    return fits * profile["time_limit"] + 600


def product(stage, manifest):
    seeds = manifest["settings"]["cv_seeds"]
    if stage == "baseline":
        actions = manifest["snapshot"].get("baseline_actions", {})
        if any(action != "refit" for action in actions.values()):
            raise ValueError(
                "Baseline model reuse/rescoring is retired; prepare a fresh refit run"
            )
        config = baseline_config(manifest)
        seed_groups = (
            [[seed] for seed in seeds] if config["sharding"] == "cell" else [seeds]
        )
        return [
            {
                "model": model,
                "action": actions.get(model, "refit"),
                "fold": fold,
                "seeds": list(unit_seeds),
            }
            for model in config["models"]
            for unit_seeds in seed_groups
            for fold in range(5)
        ]
    if stage in ("fusion_cycle", "ja_units"):
        return [{"shard_index": index, "n_shards": 5} for index in range(5)]
    if stage == "endpoint_ablation":
        return [
            {"variant": variant, "fold": fold, "seeds": seeds}
            for variant in ("fitted_train", "fc_endpoints")
            for fold in range(5)
        ]
    if stage == "few_shot":
        return [{"owner_fold": fold, "cv_seed": 100} for fold in range(5)]
    if stage == "learning_curve":
        return [
            {"owner_fold": fold, "reveal_seed": reveal, "cv_seed": 100}
            for fold in range(5)
            for reveal in (42, 43, 44)
        ]
    if stage == "selected_grid":
        artifact = manifest["artifacts"].get("figure1b_selection")
        if not artifact or artifact.get("state") != "complete":
            raise RuntimeError(
                "Upload and register validated editorial selection before selected_grid"
            )
        return [{"selection_path": artifact["path"]}]
    return [{}]


def completed(manifest, stage):
    return (
        manifest["artifacts"].get("stages", {}).get(stage, {}).get("state")
        == "complete"
    )


def require_dependencies(manifest, stage):
    missing = [
        name for name in DEPENDENCIES.get(stage, ()) if not completed(manifest, name)
    ]
    if missing:
        raise RuntimeError(f"{stage} dependencies incomplete: {missing}")
