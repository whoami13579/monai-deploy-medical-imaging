"""Connect the four MedNIST operators to MONAI Deploy's local and MAP I/O."""

import os
from pathlib import Path

from monai.deploy.conditions import CountCondition
from monai.deploy.core import Application

from operators import (
    ConfidenceCheckOperator,
    InferenceOperator,
    LoaderOperator,
    ResultWriterOperator,
    resolve_device,
    validate_score,
)


class App(Application):
    def compose(self):
        context = Application.init_app_context(self.argv)
        device = resolve_device(os.environ.get("MEDNIST_DEVICE", "auto"))
        try:
            threshold = float(os.environ.get("MEDNIST_THRESHOLD", "0.8"))
        except ValueError as exc:
            raise ValueError("MEDNIST_THRESHOLD must be a number in [0, 1].") from exc
        validate_score(threshold, "threshold")
        loader = LoaderOperator(self, CountCondition(self, 1), input_path=Path(context.input_path), name="loader")
        inference = InferenceOperator(self, model_path=Path(context.model_path), device=device, name="inference")
        confidence = ConfidenceCheckOperator(self, threshold=threshold, name="confidence_check")
        writer = ResultWriterOperator(self, output_folder=Path(context.output_path), name="result_writer")
        self.add_flow(loader, inference, {("image", "image")})
        self.add_flow(inference, confidence, {("prediction", "prediction")})
        self.add_flow(confidence, writer, {("result", "result")})


if __name__ == "__main__":
    App().run()
