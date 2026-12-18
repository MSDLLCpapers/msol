"""Predict solubility from a CSV using trusted, fitted MSol artifacts."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msol.serving import load_serving_model  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, required=True, help="Saved MSol directory."
    )
    parser.add_argument("--input", type=Path, required=True, help="Request CSV.")
    parser.add_argument("--output", type=Path, required=True, help="Prediction CSV.")
    parser.add_argument(
        "--endpoint-model", type=Path, help="Saved AutoGluonEndpoint directory."
    )
    parser.add_argument(
        "--solute-features", type=Path, help="Override the model's solute-feature CSV."
    )
    args = parser.parse_args(argv)

    import pandas as pd

    if args.input.resolve() == args.output.resolve():
        parser.error("--output must differ from --input")
    if args.solute_features is not None and not args.solute_features.is_file():
        parser.error(f"Solute-feature CSV does not exist: {args.solute_features}")
    rows = pd.read_csv(args.input)
    model = load_serving_model(args.model, args.endpoint_model)
    if args.solute_features is not None:
        model.model.solute_feature_path = str(args.solute_features.resolve())
    predictions = model.predict(rows)
    predictions.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
