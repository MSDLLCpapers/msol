"""Numerical runtime fingerprints; provisioning is the caller's responsibility."""

import importlib.metadata
import platform
import sys
from pathlib import Path

from msol.paper_workflow.provenance import sha256_file


def fusion_cycle_execution_contract(manifest):
    contract = manifest["snapshot"].get("fusion_cycle_execution")
    required = {
        "backend",
        "device",
        "pretrained",
        "repo_path",
        "checkpoint_hashes",
        "source_hashes",
    }
    if not isinstance(contract, dict) or set(contract) != required:
        raise ValueError(
            "Fusion Cycle GPU execution requires a signed checkout contract"
        )
    if (
        contract["backend"] != "local"
        or contract["device"] != "cuda"
        or contract["pretrained"] is not True
    ):
        raise ValueError(
            "Fusion Cycle GPU execution requires local CUDA pretrained inference"
        )
    repo = Path(contract["repo_path"])
    if (
        not repo.is_absolute()
        or str(repo) != contract["repo_path"]
        or ".." in repo.parts
        or contract["repo_path"] != manifest["remote_paths"].get("fusion_cycle_repo")
    ):
        raise ValueError("Fusion Cycle authorized checkout path binding mismatch")
    expected_checkpoints = {str(path) for path in _fusion_cycle_checkpoint_paths(repo)}
    expected_sources = {str(path) for path in _fusion_cycle_source_paths(repo)}
    if set(
        contract["checkpoint_hashes"]
    ) != expected_checkpoints or not expected_sources <= set(contract["source_hashes"]):
        raise ValueError(
            "Fusion Cycle requires the complete pretrained checkout inventory"
        )
    for inventory in (contract["checkpoint_hashes"], contract["source_hashes"]):
        for name, digest in inventory.items():
            path = Path(name)
            if (
                not path.is_absolute()
                or str(path) != name
                or ".." in path.parts
                or not path.is_relative_to(repo)
                or path == repo
            ):
                raise ValueError(
                    "Fusion Cycle inventory path is outside the authorized checkout"
                )
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)
            ):
                raise ValueError("Fusion Cycle inventory requires SHA256 digests")
    return contract


def fusion_cycle_cuda_evidence():
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(
            "Fusion Cycle GPU worker requires CUDA; CPU/HTTP fallback is forbidden"
        )
    index = torch.cuda.current_device()
    # Exercise the device, not merely a build flag or a scheduler label.
    torch.empty(1, device=f"cuda:{index}")
    properties = torch.cuda.get_device_properties(index)
    return {
        "available": True,
        "device_count": torch.cuda.device_count(),
        "device_index": index,
        "device_name": properties.name,
        "total_memory": properties.total_memory,
        "capability": list(torch.cuda.get_device_capability(index)),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
    }


def fusion_cycle_gpu_runtime(manifest):
    contract = fusion_cycle_execution_contract(manifest)
    cuda = fusion_cycle_cuda_evidence()
    repo = Path(contract["repo_path"]).resolve()
    for name in (*contract["checkpoint_hashes"], *contract["source_hashes"]):
        path = Path(name)
        if path.is_symlink() or not path.resolve().is_relative_to(repo):
            raise ValueError(f"Authorized Fusion Cycle checkout path escaped: {name}")
    runtime = fusion_cycle_runtime(manifest, contract["checkpoint_hashes"])
    sources = runtime["source_hashes"]
    for name, digest in contract["source_hashes"].items():
        actual = sources.get(name)
        if actual is None:
            actual = sha256_file(name)
            sources[name] = actual
        if actual != digest:
            raise ValueError(f"Authorized Fusion Cycle checkout changed: {name}")
    return {
        **runtime,
        "backend": "local",
        "device": "cuda",
        "pretrained": True,
        "cuda": cuda,
    }


def verify_fusion_cycle_gpu_receipt(manifest, receipt):
    contract = fusion_cycle_execution_contract(manifest)
    runtime = receipt.get("runtime", {})
    if (
        receipt.get("models")
        or runtime.get("backend") != "local"
        or runtime.get("device") != "cuda"
        or runtime.get("pretrained") is not True
    ):
        raise ValueError(
            "Fusion Cycle receipt requires pretrained local GPU inference without fitted models"
        )
    if (
        runtime.get("checkpoint_hashes") != contract["checkpoint_hashes"]
        or runtime.get("source_hashes") != contract["source_hashes"]
    ):
        raise ValueError("Fusion Cycle receipt checkout binding mismatch")
    cuda = runtime.get("cuda", {})
    if (
        cuda.get("available") is not True
        or type(cuda.get("device_count")) is not int
        or cuda["device_count"] < 1
        or not cuda.get("device_name")
        or not cuda.get("cuda_version")
        or not cuda.get("total_memory", 0) > 0
        or type(cuda.get("device_index")) is not int
        or not 0 <= cuda["device_index"] < cuda["device_count"]
    ):
        raise ValueError("Fusion Cycle receipt lacks actual CUDA device evidence")
    keys = [entry.get("key") for entry in receipt.get("outputs", [])]
    if (
        keys.count("fusion_cycle_predictions") != 1
        or keys.count("fusion_cycle_cache") != 1
    ):
        raise ValueError(
            "Fusion Cycle receipt requires prediction and fresh cache outputs"
        )


def runtime_versions():
    versions = {}
    for name in (
        "numpy",
        "pandas",
        "scipy",
        "lmfit",
        "chemicals",
        "thermo",
        "rdkit",
        "scikit-learn",
        "scikit-mol",
        "autogluon.tabular",
        "torch",
        "chemprop",
        "lightning",
        "packaging",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "versions": versions,
    }


def _fusion_cycle_checkpoint_paths(repo):
    paths = []
    for i in range(5):
        paths.extend(
            [
                repo / "trained_models/Mixture_models/Full" / f"MP_{i}.pt",
                repo / "trained_models/Mixture_models/Full" / f"dHfus_{i}.pt",
                repo
                / "trained_models/Mixture_models/Full"
                / f"model_gamma_mix_FT_{i * 10}.pt",
                repo / "trained_models/gamma" / f"model_final_{i}.pt",
                repo / "trained_models/MP" / f"model_{i}.pt",
                repo / "trained_models/dHfus" / f"model_{i}.pt",
            ]
        )
    return paths


def _fusion_cycle_source_paths(repo):
    return (
        repo / "Fusion_Cycle.py",
        repo / "Density/QSPR.py",
        repo / "Density/qspr_density_model.pkl",
    )


def fusion_cycle_runtime(manifest, expected_checkpoint_hashes=None):
    repo = Path(manifest["remote_paths"]["fusion_cycle_repo"])
    hashes = {
        str(path): sha256_file(path) for path in _fusion_cycle_checkpoint_paths(repo)
    }
    if expected_checkpoint_hashes is not None and hashes != expected_checkpoint_hashes:
        raise ValueError("FC completion ensemble differs from accepted base cache")
    return {
        **runtime_versions(),
        "checkpoint_hashes": hashes,
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in (
                "numpy",
                "pandas",
                "rdkit",
                "scikit-learn",
                "torch",
                "chemprop",
                "lightning",
                "packaging",
            )
        },
        "source_hashes": {
            str(path): sha256_file(path) for path in _fusion_cycle_source_paths(repo)
        },
    }
