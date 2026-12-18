"""Optional MLflow PyFunc adapter for :mod:`msol.serving`."""

from __future__ import annotations

import mlflow.pyfunc

from msol.serving import MSolServingModel


class MSolPyFuncModel(mlflow.pyfunc.PythonModel):
    """MLflow adapter for the persisted MSol serving artifacts.

    ``msol_model`` is required. ``endpoint_model`` enables endpoint fallback,
    while ``solute_features`` makes models trained with an external solute
    feature table self-contained.
    """

    def load_context(self, context):
        self.serving_model = MSolServingModel.load(
            context.artifacts["msol_model"], context.artifacts.get("endpoint_model")
        )
        solute_features = context.artifacts.get("solute_features")
        if solute_features is not None:
            self.serving_model.model.solute_feature_path = solute_features

    def predict(self, context, model_input, params=None):
        return self.serving_model.predict(model_input)


__all__ = ["MSolPyFuncModel"]
