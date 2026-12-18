"""Common receipt binding; scientific completeness remains stage-specific."""

import json
from pathlib import Path

from msol.paper_workflow.provenance import (
    csv_signature,
    execution_path,
    object_hash,
    sha256_file,
)


def verify_binding(
    receipt, *, stage, parameters, input_sha256, code_sha256, label="Receipt"
):
    for field, expected in {
        "status": "SUCCESS",
        "stage": stage,
        "parameters": parameters,
        "parameters_sha256": object_hash(parameters),
        "input_sha256": input_sha256,
        "code_sha256": code_sha256,
    }.items():
        if receipt.get(field) != expected:
            if field in {"parameters", "parameters_sha256"}:
                raise ValueError(f"{label} parameter signature mismatch: {field}")
            raise ValueError(f"{label} binding mismatch: {field}")


def verify_receipt(
    path, *, stage, parameters, input_sha256, code_sha256, root, local_root=None
):
    receipt = json.loads(Path(path).read_text())
    verify_binding(
        receipt,
        stage=stage,
        parameters=parameters,
        input_sha256=input_sha256,
        code_sha256=code_sha256,
    )
    outputs = receipt.get("outputs")
    if not isinstance(outputs, (list, dict)) or not outputs:
        raise ValueError("Receipt requires numerical outputs")
    entries = outputs.values() if isinstance(outputs, dict) else outputs
    for entry in entries:
        producer = Path(entry["path"])
        mapping = {
            "snapshot": {
                "db_execution": {
                    "root": str(root),
                    "local_root": str(local_root or root),
                }
            }
        }
        output = execution_path(mapping, entry["path"])
        if local_root is None and not producer.resolve().is_relative_to(
            Path(root).resolve()
        ):
            raise ValueError(f"Receipt output escapes execution root: {producer}")
        if sha256_file(output) != entry["sha256"]:
            raise ValueError(f"Receipt output changed: {output}")
        if output.suffix == ".csv" and csv_signature(output)["rows"] != entry["rows"]:
            raise ValueError(f"Receipt row count changed: {output}")
    return receipt
