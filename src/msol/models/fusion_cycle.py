"""FusionCycle -- the external Fusion-Cycle thermodynamic model.

One class with two backends (they wrap the *same* underlying model):

* ``backend="http"`` -- POSTs mixture grid points to a running Fusion-Cycle server
  and caches predictions to CSV. Torch-free.
* ``backend="local"`` -- imports a Fusion-Cycle **checkout** as a library and runs
  its single-solvent or binary-mixture ensembles directly. The heavy import is lazy:
  as long as every requested (solute, solvent) pair is in the ln-gamma cache, no
  torch/chemprop import happens.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib import error as urllib_error
from urllib import request as urllib_request

import numpy as np
import pandas as pd

from msol.constants import (
    FUSION_CYCLE_REPO_DEFAULT,
    FUSION_CYCLE_URL,
    LN_GAMMA_CACHE_PATH,
    LOG_CONCENTRATION_CUTOFF,
)
from msol.models.base import SolubilityModel

logger = logging.getLogger(__name__)

# =============================================================================
# Fusion-Cycle -- external thermodynamic model (HTTP server or local library)
# =============================================================================
# HTTP-backend cache columns.
_CACHE_KEY_COLUMNS = [
    "solute_smiles",
    "solvent_smiles_1",
    "solvent_smiles_2",
    "mole_fraction_1",
    "temperature_K",
]
_CACHE_VALUE_COLUMN = "concentration_mol_per_L"
_MOLE_FRACTION_DECIMALS = 6
_LN10 = math.log(10.0)


def _import_fusion_cycle(repo_path: str):
    """Import the ``Fusion_Cycle`` module from a local checkout (adds it to sys.path)."""
    if not os.path.isdir(repo_path):
        raise FileNotFoundError(
            f"Fusion-Cycle repo not found at {repo_path!r}. Clone it and set the "
            "FUSION_CYCLE_REPO environment variable (see README). This is only "
            "needed to compute ln-gamma values missing from the cache."
        )
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)
    import Fusion_Cycle  # noqa: E402  (deliberately late import)

    return Fusion_Cycle


# Internal adaptation of the authorized AIR checkout, not a new scientific model.
# Only inference scheduling below is changed; the upstream thermodynamic methods,
# density equation, five-member ensemble and ten saturation iterations are retained.
_REVIEWED_FUSION_CYCLE_SHA256 = (
    "e74d98bc0cefea7434a248173003c5491824408079d044427f1c75e4245caecc"
)
_REVIEWED_DENSITY_SHA256 = (
    "b7d8f401141a75fc89fab3d6f7a69aace128687d31821afed0e08ebfd6fc5604"
)


def _source_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _local_model(fusion_cycle, num_ensembles, mixture, batch_size, cache_models):
    """Keep upstream equations; cache models/trainers within this one instance.

    Adapted inference-only methods from the reviewed ``Fusion_Cycle.py`` on AIR
    (source hash above). No module/class/global monkeypatching is performed.
    Graphs and row descriptors are identical to upstream. Moving independent eval
    rows into batches changes scheduling only, not ensemble reduction or physics.
    The uncached path is the original library, used for AIR equivalence smoke runs.
    """
    require_cuda = os.environ.get("MSOL_FUSION_CYCLE_REQUIRE_CUDA") == "1"
    if require_cuda:
        from msol.paper_workflow.environment import fusion_cycle_cuda_evidence

        fusion_cycle_cuda_evidence()
        if (
            getattr(fusion_cycle.device, "type", str(fusion_cycle.device).split(":")[0])
            != "cuda"
        ):
            raise RuntimeError(
                "Fusion Cycle upstream device must be CUDA; CPU fallback is forbidden"
            )
        if not cache_models:
            raise ValueError(
                "Strict GPU inference requires the explicit GPU trainer adapter"
            )
    if not cache_models:
        return fusion_cycle.model(Num_ensembles=num_ensembles, mixture=mixture)

    source_hash = _source_sha256(fusion_cycle.__file__)
    if source_hash != _REVIEWED_FUSION_CYCLE_SHA256:
        raise RuntimeError(
            "Fusion-Cycle inference adapter requires the reviewed source revision: "
            f"expected {_REVIEWED_FUSION_CYCLE_SHA256}, got {source_hash}."
        )
    density_hash = _source_sha256(
        Path(fusion_cycle.__file__).parent / "Density" / "QSPR.py"
    )
    if density_hash != _REVIEWED_DENSITY_SHA256:
        raise RuntimeError(
            "Fusion-Cycle density memoization requires the reviewed QSPR source: "
            f"expected {_REVIEWED_DENSITY_SHA256}, got {density_hash}."
        )

    class CachedInferenceModel(fusion_cycle.model):
        def __init__(self):
            super().__init__(Num_ensembles=num_ensembles, mixture=mixture)
            self.loaded_models = {}
            self.trainers = {}

        def _loaded(self, model_type, checkpoint_path, single=False):
            path = str(Path(checkpoint_path).resolve())
            method = (
                "load_from_checkpoint"
                if (".ckpt" in path if single else ".pt" not in path)
                else "load_from_file"
            )
            key = (model_type, path, str(fusion_cycle.device), method)
            if key not in self.loaded_models:
                self.loaded_models[key] = getattr(model_type, method)(
                    checkpoint_path, map_location=fusion_cycle.device
                )
            return self.loaded_models[key]

        def _ensemble(self, checkpoint_paths, loader, model_type, single=False):
            if single not in self.trainers:
                options = dict(logger=False, enable_progress_bar=False)
                if not single:
                    options.update(accelerator="auto", devices=1, deterministic="warn")
                if require_cuda:
                    options.update(accelerator="gpu", devices=1)
                self.trainers[single] = fusion_cycle.pl.Trainer(**options)
            predictions = []
            for path in checkpoint_paths:
                model = self._loaded(model_type, path, single)
                with fusion_cycle.torch.inference_mode():
                    batches = self.trainers[single].predict(model, loader)
                predictions.append(
                    np.concatenate(
                        [
                            t.detach().cpu().numpy()
                            if hasattr(t, "detach")
                            else np.asarray(t)
                            for t in batches
                        ],
                        axis=0,
                    )
                )
            return predictions

        def predict_single(self, checkpoint_path_list, df_test):
            datapoints = [
                fusion_cycle.data.MoleculeDatapoint.from_smi(smi)
                for smi in df_test["solute_smiles_canonical"].values
            ]
            featurizer = fusion_cycle.featurizers.SimpleMoleculeMolGraphFeaturizer()
            dataset = fusion_cycle.data.MoleculeDataset(
                datapoints, featurizer=featurizer
            )
            loader = fusion_cycle.DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=fusion_cycle.data.collate_batch,
                drop_last=False,
            )
            return self._ensemble(
                checkpoint_path_list, loader, fusion_cycle.models.MPNN, single=True
            )

        def predict(self, checkpoint_path_list, df_test, x):
            if self.mixture:
                frame = self._prepare_mixture_dataframe(df_test, x)
                smiles = frame[
                    [
                        "solute_smiles_canonical",
                        "solvent1_smiles_canonical",
                        "solvent2_smiles_canonical",
                    ]
                ].values
                fractions = frame["molefrac"].fillna(1.0).values
                targets = frame[["MP_std"]].values
                descriptors = frame[["x", "Temperature [K]"]].values
                solutes = [
                    fusion_cycle.MoleculeDatapoint.from_smi(s[0], y, x_d=d)
                    for s, y, d in zip(smiles, targets, descriptors)
                ]
                first = [
                    fusion_cycle.ComponentDatapoint.from_smi(s[1], w_fp=f)
                    for s, f in zip(smiles, fractions)
                ]
                second = [
                    fusion_cycle.ComponentDatapoint.from_smi(s[2], w_fp=1 - f)
                    if not self._missing_smiles(s[2])
                    else fusion_cycle.ComponentDatapoint(None)
                    for s, f in zip(smiles, fractions)
                ]
                dataset = fusion_cycle.MixtureDataset(
                    [
                        fusion_cycle.MoleculeDataset(solutes),
                        fusion_cycle.ComponentDataset(first),
                        fusion_cycle.ComponentDataset(second),
                    ]
                )
                # Preserve upstream's mixture batch size and collator exactly.
                loader = fusion_cycle.DataLoader(
                    dataset,
                    batch_size=64,
                    shuffle=False,
                    collate_fn=fusion_cycle.collate_mixture,
                )
                predictions = self._ensemble(
                    checkpoint_path_list, loader, fusion_cycle.MixtureMPNN
                )
                values = np.array([p.flatten() for p in predictions])
            else:
                smiles = df_test[
                    ["solute_smiles_canonical", "solvent_smiles_canonical"]
                ].values
                descriptors = np.concatenate(
                    [x, df_test[["Temperature [K]"]].to_numpy()], axis=1
                )
                featurizer = fusion_cycle.featurizers.SimpleMoleculeMolGraphFeaturizer()
                datasets = [
                    fusion_cycle.data.MoleculeDataset(
                        [
                            fusion_cycle.data.MoleculeDatapoint.from_smi(smi, x_d=d)
                            for smi, d in zip(smiles[:, i], descriptors)
                        ],
                        featurizer,
                    )
                    for i in range(2)
                ]
                dataset = fusion_cycle.data.MulticomponentDataset(datasets)
                loader = fusion_cycle.DataLoader(
                    dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    collate_fn=fusion_cycle.data.collate_multicomponent,
                    drop_last=False,
                )
                predictions = self._ensemble(
                    checkpoint_path_list, loader, fusion_cycle.multi.MulticomponentMPNN
                )
                values = np.array(predictions)[:, :, 0]
            df_test["ln_gamma"] = values.mean(axis=0)
            df_test["ln_gamma_std"] = values.std(axis=0)
            return df_test

    return CachedInferenceModel()


@dataclass
class FusionCycle(SolubilityModel):
    """External Fusion-Cycle solubility model with HTTP or local-library backends.

    Both backends wrap the same underlying chemprop-based thermodynamic model.

    Parameters
    ----------
    backend:
        ``"http"`` (query a running Fusion-Cycle server) or ``"local"`` (import a
        Fusion-Cycle checkout as a library).
    url, timeout_s, mixture_strategy, cache_path:
        HTTP-backend options. ``mixture_strategy`` is ``"mixture"`` (send both
        solvents + mole fraction; true composition-dependent curves) or
        ``"dominant"`` (send only the higher-mole-fraction solvent). ``cache_path``
        is a CSV cache of predictions keyed on
        (solute, solvent 1, solvent 2, mole fraction, temperature).
    num_ensembles, ln_gamma_cache_path, repo_path:
        Local-backend options. ``repo_path`` defaults to the ``FUSION_CYCLE_REPO``
        env var (then :data:`FUSION_CYCLE_REPO_DEFAULT`). ln-gamma predictions are
        memoized to ``ln_gamma_cache_path`` so the local backend stays torch-free
        while every needed pair is cached.
    local_batch_size, cache_local_models:
        Independent pure/generic MPNN eval rows per batch (mixture stays at the
        upstream 64), and instance-scoped checkpoint/trainer reuse. Disabling
        reuse selects untouched upstream inference for explicit AIR smoke checks.
    """

    backend: str = "http"
    # HTTP backend.
    url: str = FUSION_CYCLE_URL
    timeout_s: float = 7200.0
    mixture_strategy: str = "mixture"
    cache_path: str | None = None
    # Local backend.
    num_ensembles: int = 5
    ln_gamma_cache_path: str | None = LN_GAMMA_CACHE_PATH
    repo_path: str | None = None
    local_batch_size: int = 64
    cache_local_models: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.backend not in ("http", "local"):
            raise ValueError(
                f"Unknown backend {self.backend!r} (expected 'http' or 'local')."
            )
        if self.local_batch_size < 1:
            raise ValueError("local_batch_size must be positive.")
        if self.repo_path is None:
            self.repo_path = os.environ.get(
                "FUSION_CYCLE_REPO", FUSION_CYCLE_REPO_DEFAULT
            )
        # Lazy local-model state.
        self._model = None
        self._mixture_model = None
        self._gamma_ckpts = None
        self._ln_gamma_cache: dict[tuple[str, str, float], float] = {}
        self._density_cache: dict[str, float] = {}
        if self.backend == "local":
            self._load_ln_gamma_cache()

    # -- HTTP backend -----------------------------------------------------------
    def _build_payload(self, X: pd.DataFrame) -> dict:
        solute = X[self.solute_smiles_column].astype(str).tolist()
        s1 = X[self.solvent_smiles_columns[0]].tolist()
        s2 = X[self.solvent_smiles_columns[1]].tolist()
        mf1 = X[self.mole_fraction_columns[0]].astype(float).to_numpy()
        temp = X[self.temperature_column].astype(float).tolist()
        n = len(X)

        def _clean(smi):
            if smi is None or (isinstance(smi, float) and np.isnan(smi)) or smi == "":
                return None
            return str(smi)

        s1 = [_clean(s) for s in s1]
        s2 = [_clean(s) for s in s2]

        payload = {
            "solute_smiles": solute,
            "temperature": temp,
            "density": [None] * n,  # let the server's QSPR fill missing densities
        }

        if self.mixture_strategy == "mixture":
            # Solvent 1 carries mole fraction mf1; solvent 2 gets the remainder.
            payload["solvent_smiles"] = [s if s is not None else "" for s in s1]
            payload["solvent2_smiles"] = s2
            payload["molefrac"] = [float(m) for m in mf1]
        elif self.mixture_strategy == "dominant":
            payload["solvent_smiles"] = [
                (a if m >= 0.5 else b) or "" for a, b, m in zip(s1, s2, mf1)
            ]
        else:
            raise ValueError(
                f"Unknown mixture_strategy: {self.mixture_strategy!r} "
                "(expected 'mixture' or 'dominant')."
            )
        return payload

    def _post(self, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib_request.Request(
            self.url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib_error.URLError as exc:
            raise RuntimeError(
                f"Failed to reach Fusion-Cycle server at {self.url}: {exc}. "
                "Is Fusion_Cycle_Server.py running?"
            ) from exc
        return body

    def _query_server(self, X: pd.DataFrame) -> np.ndarray:
        """POST the rows in X to the server and return linear mol/L predictions."""
        payload = self._build_payload(X)
        logger.info(
            "Requesting %d Fusion-Cycle predictions (strategy=%s) from %s",
            len(X),
            self.mixture_strategy,
            self.url,
        )
        body = self._post(payload)
        if body.get("status") != "SUCCESS":
            raise RuntimeError(f"Fusion-Cycle error: {body.get('error')}")
        results = body.get("results", [])
        if len(results) != len(X):
            raise RuntimeError(
                f"Fusion-Cycle returned {len(results)} results for {len(X)} inputs."
            )
        # Each result is log10(solubility in mol/L); coerce defensively to a scalar.
        log_s = np.array(
            [float(np.ravel(np.asarray(r, dtype=float))[0]) for r in results],
            dtype=float,
        )
        return np.power(10.0, log_s)

    def _cache_keys(self, X: pd.DataFrame) -> pd.Series:
        def _norm_smiles(smi):
            if smi is None or (isinstance(smi, float) and np.isnan(smi)) or smi == "":
                return ""
            return str(smi)

        solute = X[self.solute_smiles_column].map(_norm_smiles)
        s1 = X[self.solvent_smiles_columns[0]].map(_norm_smiles)
        s2 = X[self.solvent_smiles_columns[1]].map(_norm_smiles)
        mf1 = (
            X[self.mole_fraction_columns[0]]
            .astype(float)
            .round(_MOLE_FRACTION_DECIMALS)
        )
        temp = X[self.temperature_column].astype(float)
        return pd.Series(list(zip(solute, s1, s2, mf1, temp)), index=X.index)

    def _load_cache(self) -> dict:
        if not self.cache_path or not Path(self.cache_path).exists():
            return {}
        df = pd.read_csv(self.cache_path)
        expected = _CACHE_KEY_COLUMNS + [_CACHE_VALUE_COLUMN]
        if not all(col in df.columns for col in expected):
            logger.warning(
                "Ignoring Fusion-Cycle cache %s: missing expected columns.",
                self.cache_path,
            )
            return {}

        def _norm_smiles(smi):
            if smi is None or (isinstance(smi, float) and pd.isna(smi)) or smi == "":
                return ""
            return str(smi)

        cache = {}
        for _, row in df.iterrows():
            key = (
                _norm_smiles(row["solute_smiles"]),
                _norm_smiles(row["solvent_smiles_1"]),
                _norm_smiles(row["solvent_smiles_2"]),
                round(float(row["mole_fraction_1"]), _MOLE_FRACTION_DECIMALS),
                float(row["temperature_K"]),
            )
            cache[key] = float(row[_CACHE_VALUE_COLUMN])
        return cache

    def _append_cache(self, X: pd.DataFrame, preds: np.ndarray) -> None:
        if not self.cache_path:
            return
        rows = pd.DataFrame(
            {
                "solute_smiles": X[self.solute_smiles_column].astype(str).values,
                "solvent_smiles_1": X[self.solvent_smiles_columns[0]]
                .astype(str)
                .values,
                "solvent_smiles_2": X[self.solvent_smiles_columns[1]].values,
                "mole_fraction_1": X[self.mole_fraction_columns[0]]
                .astype(float)
                .round(_MOLE_FRACTION_DECIMALS)
                .values,
                "temperature_K": X[self.temperature_column].astype(float).values,
                _CACHE_VALUE_COLUMN: preds,
            }
        )
        path = Path(self.cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = not path.exists()
        rows.to_csv(path, mode="a", header=header, index=False)

    def _predict_http(self, X: pd.DataFrame) -> np.ndarray:
        keys = self._cache_keys(X)
        cache = self._load_cache()
        cached = keys.map(lambda k: cache.get(k, np.nan))
        missing_mask = cached.isna().to_numpy()
        n_missing = int(missing_mask.sum())

        if n_missing:
            if cache:
                logger.info(
                    "Fusion-Cycle cache hit for %d/%d rows; querying %d.",
                    len(X) - n_missing,
                    len(X),
                    n_missing,
                )
            X_missing = X.loc[missing_mask]
            preds_missing = self._query_server(X_missing)
            self._append_cache(X_missing, preds_missing)
            cached_values = cached.to_numpy(dtype=float)
            cached_values[missing_mask] = preds_missing
        else:
            logger.info(
                "Fusion-Cycle cache hit for all %d rows (no server call).", len(X)
            )
            cached_values = cached.to_numpy(dtype=float)
        return cached_values

    def predict_endpoints_http(
        self, pairs: list[tuple[str, str]], temperature: float
    ) -> dict[tuple[str, str], float]:
        """Zero-shot log10(mol/L) per (solute, solvent) via the HTTP server.

        Each pure-solvent endpoint is queried as a single-solvent mixture
        (``mole_fraction_1 = 1.0``, empty second solvent), so the torch work runs
        server-side and the results share the CSV cache in :meth:`predict`. No
        local torch/Fusion-Cycle checkout needed. HTTP backend only.
        """
        if self.backend != "http":
            raise RuntimeError(
                f"predict_endpoints_http() requires backend='http' "
                f"(got {self.backend!r})."
            )
        unique_pairs = list(dict.fromkeys(pairs))
        X = pd.DataFrame(
            {
                self.solute_smiles_column: [s for s, _ in unique_pairs],
                self.solvent_smiles_columns[0]: [v for _, v in unique_pairs],
                self.solvent_smiles_columns[1]: [""] * len(unique_pairs),
                self.mole_fraction_columns[0]: [1.0] * len(unique_pairs),
                self.mole_fraction_columns[1]: [0.0] * len(unique_pairs),
                self.temperature_column: [float(temperature)] * len(unique_pairs),
            }
        )
        conc = self._predict_http(X)  # linear mol/L
        logS = np.log10(np.clip(conc, LOG_CONCENTRATION_CUTOFF, None))
        return {pair: float(v) for pair, v in zip(unique_pairs, logS)}

    def predict_reference_ensemble_http(
        self,
        solute: str,
        target_solvent: str,
        references: list[tuple[str, float]],
        temperature: float,
    ) -> float | None:
        """HTTP analogue of :meth:`predict_reference_ensemble` (no local torch).

        The local (ln-gamma) estimate is ``logS_ref_meas - (lnG_target -
        lnG_ref)/ln10`` per reference. For the same solute the zero-shot
        Fusion-Cycle log-solubilities satisfy ``logS_ZS = c(solute) - lnG/ln10 +
        density_term``, so the ``lnG_target - lnG_ref`` difference equals
        ``logS_ZS(target) - logS_ZS(ref)`` (the solute-fusion term cancels; the
        small solvent density-ratio term is dropped, matching the local path).
        Each reference thus contributes ``logS_ref_meas + logS_ZS(target) -
        logS_ZS(ref)``, averaged over references. All zero-shot solubilities come
        from the shared, CSV-cached HTTP endpoint. HTTP backend only.
        """
        if self.backend != "http":
            raise RuntimeError(
                f"predict_reference_ensemble_http() requires backend='http' "
                f"(got {self.backend!r})."
            )
        if not references:
            return None
        pairs = [(solute, target_solvent)] + [(solute, s) for s, _ in references]
        zs = self.predict_endpoints_http(pairs, temperature)
        logS_zs_target = zs[(solute, target_solvent)]
        estimates = [
            logS_meas + (logS_zs_target - zs[(solute, ref_solvent)])
            for ref_solvent, logS_meas in references
        ]
        return float(np.mean(estimates))

    # -- Local backend ----------------------------------------------------------
    def _load_ln_gamma_cache(self) -> None:
        if not self.ln_gamma_cache_path or not Path(self.ln_gamma_cache_path).exists():
            return
        df = pd.read_csv(self.ln_gamma_cache_path)
        expected = {"solute", "solvent", "temperature", "ln_gamma"}
        if not expected.issubset(df.columns):
            logger.warning(
                "Ignoring ln-gamma cache %s: missing expected columns.",
                self.ln_gamma_cache_path,
            )
            return
        for _, row in df.iterrows():
            key = (
                str(row["solute"]),
                str(row["solvent"]),
                round(float(row["temperature"]), 2),
            )
            self._ln_gamma_cache[key] = float(row["ln_gamma"])
        logger.info(
            "Loaded %d cached ln-gamma values from %s.",
            len(self._ln_gamma_cache),
            self.ln_gamma_cache_path,
        )

    def _append_ln_gamma_cache(self, rows: list[tuple[str, str, float, float]]) -> None:
        if not self.ln_gamma_cache_path or not rows:
            return
        df = pd.DataFrame(
            rows, columns=["solute", "solvent", "temperature", "ln_gamma"]
        )
        path = Path(self.ln_gamma_cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = not path.exists()
        df.to_csv(path, mode="a", header=header, index=False)

    def _ensure_model(self) -> None:
        """Lazily import + construct the Fusion-Cycle model (only on a cache miss)."""
        if self._model is not None:
            return
        fusion_cycle = _import_fusion_cycle(self.repo_path)
        self._model = _local_model(
            fusion_cycle,
            self.num_ensembles,
            False,
            self.local_batch_size,
            self.cache_local_models,
        )
        self._gamma_ckpts = [
            self._model._model_path("gamma", f"model_final_{i}.pt")
            for i in range(self.num_ensembles)
        ]
        missing = [c for c in self._gamma_ckpts if not os.path.exists(c)]
        if missing:
            raise FileNotFoundError(
                f"Fusion-Cycle gamma checkpoints not found: {missing}"
            )

    def _ensure_mixture_model(self) -> None:
        """Lazily construct Fusion-Cycle's true binary-mixture model."""
        if self._mixture_model is not None:
            return
        fusion_cycle = _import_fusion_cycle(self.repo_path)
        self._mixture_model = _local_model(
            fusion_cycle,
            self.num_ensembles,
            True,
            self.local_batch_size,
            self.cache_local_models,
        )
        mixture_dir = (
            Path(self.repo_path) / "trained_models" / "Mixture_models" / "Full"
        )
        expected = (
            [mixture_dir / f"MP_{i}.pt" for i in range(self.num_ensembles)]
            + [mixture_dir / f"dHfus_{i}.pt" for i in range(self.num_ensembles)]
            + [
                mixture_dir / f"model_gamma_mix_FT_{i * 10}.pt"
                for i in range(self.num_ensembles)
            ]
        )
        missing = [str(path) for path in expected if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"Fusion-Cycle mixture checkpoints not found: {missing}"
            )

    def predict_ln_gamma(
        self, pairs: list[tuple[str, str]], temperature: float
    ) -> dict[tuple[str, str], float]:
        """ln gamma at infinite dilution for each (solute, solvent) pair.

        Uses the memo/CSV cache; only uncached pairs invoke the model (imported
        lazily) and are then persisted. Local backend only.
        """
        self._require_local("predict_ln_gamma")
        temp_key = round(float(temperature), 2)
        result: dict[tuple[str, str], float] = {}
        to_query: list[tuple[str, str]] = []
        for solute, solvent in pairs:
            cache_key = (solute, solvent, temp_key)
            if cache_key in self._ln_gamma_cache:
                result[(solute, solvent)] = self._ln_gamma_cache[cache_key]
            elif (solute, solvent) not in dict.fromkeys(to_query):
                to_query.append((solute, solvent))

        if to_query:
            self._ensure_model()
            frame = pd.DataFrame(
                {
                    "solute_smiles_canonical": [s for s, _ in to_query],
                    "solvent_smiles_canonical": [v for _, v in to_query],
                    "Temperature [K]": [float(temperature)] * len(to_query),
                }
            )
            x = np.zeros((len(frame), 1))  # infinite dilution
            out = self._model.predict(self._gamma_ckpts, frame, x)
            ln_gamma = np.asarray(out["ln_gamma"], dtype=float)
            new_rows = []
            for (solute, solvent), value in zip(to_query, ln_gamma):
                self._ln_gamma_cache[(solute, solvent, temp_key)] = float(value)
                result[(solute, solvent)] = float(value)
                new_rows.append((solute, solvent, float(temperature), float(value)))
            self._append_ln_gamma_cache(new_rows)
        return result

    def predict_endpoints(
        self, pairs: list[tuple[str, str]], temperature: float
    ) -> dict[tuple[str, str], float]:
        """Zero-shot log10(mol/L) solubility per (solute, solvent) via the full cycle.

        Local-backend path: runs the Fusion-Cycle library directly (imports torch).
        The ``"fusion_cycle"`` endpoint source in ``populate_endpoints`` prefers the
        HTTP backend (:meth:`predict_endpoints_http`), which offloads this to a
        running server and is CSV-cached; this local path is kept for offline use.
        """
        self._require_local("predict_endpoints")
        triples = [(s, v, float(temperature)) for s, v in dict.fromkeys(pairs)]
        results = self.predict_endpoint_triples(triples)
        return {(s, v): results[(s, v, t)] for s, v, t in triples}

    def predict_endpoint_triples(
        self, triples: list[tuple[str, str, float]]
    ) -> dict[tuple[str, str, float], float]:
        """Predict dedicated pure-solvent log10(mol/L) at varied temperatures.

        Exact triples, not rounded temperatures, are deduplicated in input order.
        One full-cycle call handles the entire universe, including mixed solid /
        liquid solutes, using upstream's unchanged per-row phase split.
        """
        unique = list(dict.fromkeys((s, v, float(t)) for s, v, t in triples))
        if not unique:
            return {}
        for key in unique:
            if not key[0] or not key[1] or not np.isfinite(key[2]) or key[2] <= 0:
                raise ValueError(f"Invalid Fusion-Cycle pure triple: {key!r}")
        if self.backend == "http":
            frame = pd.DataFrame(
                {
                    self.solute_smiles_column: [s for s, _, _ in unique],
                    self.solvent_smiles_columns[0]: [v for _, v, _ in unique],
                    self.solvent_smiles_columns[1]: "",
                    self.mole_fraction_columns[0]: 1.0,
                    self.mole_fraction_columns[1]: 0.0,
                    self.temperature_column: [t for _, _, t in unique],
                }
            )
            concentrations = self._predict_http(frame)
            if not np.isfinite(concentrations).all() or (concentrations <= 0).any():
                raise RuntimeError(
                    "Fusion-Cycle pure concentrations must be finite and positive."
                )
            values = np.log10(concentrations)
        else:
            self._ensure_model()
            frame = pd.DataFrame(
                {
                    "solute_smiles_canonical": [s for s, _, _ in unique],
                    "solvent_smiles_canonical": [v for _, v, _ in unique],
                    "Temperature [K]": [t for _, _, t in unique],
                }
            )
            self._prepare_local_densities(frame, mixture=False)
            values = np.asarray(
                self._model.calculate_solubility(frame), dtype=float
            ).reshape(-1)
        if len(values) != len(unique):
            raise RuntimeError(
                f"Fusion-Cycle returned {len(values)} endpoints for {len(unique)} triples."
            )
        for key, value in zip(unique, values):
            if not np.isfinite(value):
                raise RuntimeError(
                    f"Nonfinite Fusion-Cycle endpoint for exact triple {key!r}: {value}"
                )
        return {key: float(value) for key, value in zip(unique, values)}

    def _prepare_local_densities(self, frame, mixture):
        """Memoize upstream's 298-K, solvent-only QSPR without changing its units.

        Upstream repeatedly unpickles the QSPR model and computes RDKit descriptors
        per row. Its function ignores solute and temperature, so each unique solvent
        needs exactly one evaluation; upstream still computes the mixture density.
        """
        if not self.cache_local_models:
            return
        columns = (
            [
                ("solvent1_smiles_canonical", "solvent1_density"),
                ("solvent2_smiles_canonical", "solvent2_density"),
            ]
            if mixture
            else [("solvent_smiles_canonical", "solvent_density")]
        )
        solvents = set()
        for smiles, _ in columns:
            solvents.update(s for s in frame[smiles] if pd.notna(s) and s != "")
        missing = sorted(solvents - self._density_cache.keys())
        if missing:
            library = _import_fusion_cycle(self.repo_path)
            query = pd.DataFrame({"solvent_smiles_canonical": missing})
            result = library.fill_solvent_density(query)
            for solvent, density in zip(missing, result["solvent_density"]):
                if not np.isfinite(density) or density <= 0:
                    raise RuntimeError(
                        f"Invalid upstream Fusion-Cycle QSPR density for {solvent!r}: {density}"
                    )
                self._density_cache[solvent] = float(density)
        for smiles, density in columns:
            frame[density] = frame[smiles].map(self._density_cache)

    def local_runtime_provenance(self):
        """Scientific source and instance scheduling evidence for AIR receipts."""
        self._require_local("local_runtime_provenance")
        root = Path(self.repo_path)
        paths = [
            root / "Fusion_Cycle.py",
            root / "Density" / "QSPR.py",
            root / "Density" / "qspr_density_model.pkl",
        ]
        loaded = {}
        for name, model in (("pure", self._model), ("mixture", self._mixture_model)):
            if model is not None:
                loaded[name] = {
                    "N_iteration": model.N_iteration,
                    "thresh": model.thresh,
                    "Num_ensembles": model.Num_ensembles,
                    "loaded_checkpoint_paths": sorted(
                        {key[1] for key in getattr(model, "loaded_models", {})}
                    ),
                    "checkpoint_hashes": {
                        path: _source_sha256(path)
                        for path in sorted(
                            {key[1] for key in getattr(model, "loaded_models", {})}
                        )
                    },
                }
        return {
            "source_hashes": {str(p): _source_sha256(p) for p in paths},
            "adapter": "instance_cached_ensemble_v1"
            if self.cache_local_models
            else "upstream_unmodified",
            "pure_batch_size": self.local_batch_size if self.cache_local_models else 1,
            "mixture_batch_size": 64,
            "density_policy": "upstream_298K_QSPR_then_upstream_mixture_equation",
            "n_cached_solvents": len(self._density_cache),
            "models": loaded,
        }

    def predict_reference_ensemble(
        self,
        solute: str,
        target_solvent: str,
        references: list[tuple[str, float]],
        temperature: float,
    ) -> float | None:
        """Predict log10(mol/L) in ``target_solvent`` from N measured references.

        ``references`` is a list of ``(reference_solvent, measured_logS)`` for the
        same solute (Al Ibrahim et al., JACS 2025, eq. 10). Returns None if there are
        no references. Local backend only.
        """
        self._require_local("predict_reference_ensemble")
        if not references:
            return None
        pairs = [(solute, target_solvent)] + [(solute, s) for s, _ in references]
        ln_gamma = self.predict_ln_gamma(pairs, temperature)
        ln_g_target = ln_gamma[(solute, target_solvent)]
        estimates = []
        for ref_solvent, logS_meas in references:
            ln_g_ref = ln_gamma[(solute, ref_solvent)]
            estimates.append(logS_meas - (ln_g_target - ln_g_ref) / _LN10)
        return float(np.mean(estimates))

    def _predict_local(self, X: pd.DataFrame) -> np.ndarray:
        """Zero-shot mixture solubility through Fusion-Cycle's mixture ensemble."""
        self._require_local("_predict_local")
        self._ensure_mixture_model()
        frame = pd.DataFrame(
            {
                "solute_smiles_canonical": X[self.solute_smiles_column]
                .astype(str)
                .to_numpy(),
                "solvent1_smiles_canonical": X[
                    self.solvent_smiles_columns[0]
                ].to_numpy(),
                "solvent2_smiles_canonical": X[
                    self.solvent_smiles_columns[1]
                ].to_numpy(),
                "molefrac": X[self.mole_fraction_columns[0]].astype(float).to_numpy(),
                "Temperature [K]": X[self.temperature_column].astype(float).to_numpy(),
            }
        )
        self._prepare_local_densities(frame, mixture=True)
        logS = np.asarray(
            self._mixture_model.calculate_solubility(frame), dtype=float
        ).reshape(-1)
        if len(logS) != len(frame) or not np.isfinite(logS).all():
            raise RuntimeError(
                "Fusion-Cycle mixture output is incomplete or nonfinite."
            )
        concentrations = np.power(10.0, logS)
        if not np.isfinite(concentrations).all() or (concentrations <= 0).any():
            raise RuntimeError(
                "Fusion-Cycle mixture concentrations must be finite and positive."
            )
        return concentrations

    # -- dispatch ---------------------------------------------------------------
    def _require_local(self, method: str) -> None:
        if self.backend != "local":
            raise RuntimeError(
                f"{method}() requires backend='local' (got {self.backend!r})."
            )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Mixture solubility (linear mol/L) for the rows in ``X``."""
        if self.backend == "http":
            return self._predict_http(X)
        return self._predict_local(X)
