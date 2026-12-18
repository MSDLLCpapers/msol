import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from msol.paper_workflow import execution

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def descriptors():
    spec = importlib.util.spec_from_file_location(
        "synergy_descriptors", ROOT / "scripts" / "07_synergy_descriptors.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_examples_require_explicit_selection(monkeypatch, descriptors):
    monkeypatch.setattr(sys, "argv", ["07_synergy_descriptors.py"])
    with pytest.raises(SystemExit) as exc:
        descriptors.main()
    assert exc.value.code == 2


def test_duplicate_example_smiles_are_rejected(monkeypatch, tmp_path, descriptors):
    monkeypatch.setattr(
        sys,
        "argv",
        ["07_synergy_descriptors.py", "--example-solute-smiles", "CCO", "OCC"],
    )
    monkeypatch.setattr(descriptors, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(
        descriptors,
        "build_labeled_curve_table",
        lambda **_: (pd.DataFrame({"solute_smiles": ["CCO"]}), pd.DataFrame()),
    )
    monkeypatch.setattr(descriptors, "populate_endpoints", lambda table, *a, **k: table)
    with pytest.raises(ValueError, match="distinct"):
        descriptors.main()


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        ("00_export_snapshot.py", [str(Path("scripts") / "00_export_snapshot.py")]),
        ("msol.paper_workflow.example", ["-m", "msol.paper_workflow.example"]),
    ],
)
def test_execute_builds_platform_native_script_path(monkeypatch, script, expected):
    calls = []
    monkeypatch.setattr(
        execution.subprocess, "run", lambda command, **kwargs: calls.append(command)
    )
    execution.execute(script, "--help")
    assert calls == [[sys.executable, *expected, "--help"]]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["01_train_msol.py", "02_train_direct.py"])
def test_saved_model_evaluation_never_trains_or_saves(name, tmp_path):
    with pytest.raises(ValueError, match="only scores existing folds"):
        _script(name).main(saved_models_dir=tmp_path, save_models=True)


def test_saved_direct_fold_loads_pipeline_and_forest(tmp_path):
    import pickle

    (tmp_path / "descriptor_pipeline.pkl").write_bytes(pickle.dumps("pipeline"))
    (tmp_path / "random_forest.pkl").write_bytes(pickle.dumps("forest"))
    module = _script("02_train_direct.py")
    assert module._load_saved_direct(tmp_path) == ("forest", "pipeline")


def test_loaded_models_skip_unused_solute_feature_tables():
    from types import SimpleNamespace

    from msol.models.msol import _drop_unused_solute_features

    unused = SimpleNamespace(
        _kept_columns=["f1", "endpoint_1"], solute_feature_path="x"
    )
    used = SimpleNamespace(_kept_columns=["f1", "solute_EPSA"], solute_feature_path="x")
    _drop_unused_solute_features(unused)
    _drop_unused_solute_features(used)
    assert unused.solute_feature_path is None
    assert used.solute_feature_path == "x"


def test_download_model_verifies_and_unpacks(tmp_path, monkeypatch):
    import hashlib
    import io
    import json
    import tarfile

    module = _script("download_model.py")
    cell = tmp_path / "seed100_fold0"
    (cell / "endpoint_autogluon").mkdir(parents=True)
    (cell / "msol_state.pkl").write_bytes(b"state")
    archive = tmp_path / module.archive_name("seed100_fold0")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(cell, arcname="seed100_fold0")
    data = archive.read_bytes()
    md5, sha = hashlib.md5(data).hexdigest(), hashlib.sha256(data).hexdigest()
    record = {
        "files": [
            {
                "key": archive.name,
                "size": len(data),
                "checksum": f"md5:{md5}",
                "links": {"self": "archive"},
            },
            {
                "key": "MANIFEST.sha256",
                "size": 1,
                "checksum": "md5:0",
                "links": {"self": "manifest"},
            },
        ]
    }
    payloads = {
        "archive": data,
        "manifest": f"{sha}  {archive.name}\n".encode(),
    }

    def urlopen(url, timeout):
        if url.startswith("https://zenodo.org/api/records/"):
            return io.BytesIO(json.dumps(record).encode())
        return io.BytesIO(payloads[url])

    monkeypatch.setattr(module.urllib.request, "urlopen", urlopen)
    dest = tmp_path / "artifacts" / "msol"
    module.main(["--record", "1", "--dest", str(dest)])
    assert (dest / "msol_state.pkl").read_bytes() == b"state"
    assert (dest / "endpoint_autogluon").is_dir()

    payloads["manifest"] = f"{'0' * 64}  {archive.name}\n".encode()
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        module.main(["--record", "1", "--dest", str(dest), "--force"])
