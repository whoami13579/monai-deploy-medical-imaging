"""MedNIST single-image classifier operators for MONAI Deploy App SDK 3.5.0."""

import hashlib
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image as PILImage
from monai.transforms import Compose, EnsureChannelFirst, EnsureType, ScaleIntensity

from monai.deploy.core import Image, Operator, OperatorSpec

# Ordering and transforms follow Project MONAI's MedNIST classifier example.
CLASSES = ("AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT")
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
TRANSFORM = Compose([EnsureChannelFirst(channel_dim="no_channel"), ScaleIntensity(), EnsureType()])


def load_image(path: Path) -> Image:
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in FORMATS)
        if len(files) != 1:
            raise ValueError(f"Expected exactly one JPEG or PNG in {path}, found {len(files)}.")
        path = files[0]
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    if path.suffix.lower() not in FORMATS:
        raise ValueError(f"Unsupported image extension: {path.suffix}")
    try:
        with PILImage.open(path) as source:
            if source.format != FORMATS[path.suffix.lower()] or source.size != (64, 64):
                raise ValueError(f"Expected 64×64 {FORMATS[path.suffix.lower()]}: {path}")
            array = np.array(source.convert("L"))
    except OSError as exc:
        raise ValueError(f"Cannot decode image {path}: {exc}") from exc
    return Image(array, metadata={"filename": path.name})


def preprocess(array: np.ndarray) -> torch.Tensor:
    if array.shape != (64, 64) or array.dtype != np.uint8:
        raise ValueError("Expected a 64×64 uint8 grayscale image.")
    return TRANSFORM(array)[None].float().as_tensor()


def model_file(path: Path) -> Path:
    if path.is_dir():
        files = sorted(p for p in path.rglob("classifier.zip") if p.is_file())
        if len(files) != 1:
            raise ValueError(f"Expected exactly one classifier.zip under {path}, found {len(files)}.")
        return files[0]
    if not path.is_file():
        raise FileNotFoundError(f"TorchScript model not found: {path}")
    return path


def resolve_device(setting: str) -> torch.device:
    if setting not in ("auto", "cpu", "cuda"):
        raise ValueError("MEDNIST_DEVICE must be auto, cpu, or cuda.")
    if setting == "auto":
        setting = "cuda" if torch.cuda.is_available() else "cpu"
    if setting == "cuda" and not torch.cuda.is_available():
        raise ValueError("MEDNIST_DEVICE=cuda requires an available CUDA device.")
    return torch.device(setting)


def classify(logits: torch.Tensor) -> tuple[str, float]:
    if logits.shape != (1, len(CLASSES)) or not torch.isfinite(logits).all():
        raise ValueError("Classifier must return six finite logits for one image.")
    score, index = logits.softmax(dim=1).max(dim=1)
    return CLASSES[index.item()], score.item()


def validate_score(value, name: str) -> None:
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite number in [0, 1].")


def add_review_flag(prediction: dict, threshold: float) -> dict:
    validate_score(threshold, "threshold")
    validate_score(prediction["confidence"], "confidence")
    return {**prediction, "review_required": prediction["confidence"] < threshold}


def write_result(result: dict, folder: Path) -> Path:
    fields = {"image", "prediction", "confidence", "model_version", "inference_time_ms", "review_required"}
    if result.keys() != fields:
        raise ValueError("Result fields do not match the MedNIST JSON contract.")
    if not isinstance(result["image"], str) or not result["image"] or Path(result["image"]).name != result["image"]:
        raise ValueError("image must be a filename.")
    if result["prediction"] not in CLASSES or not isinstance(result["model_version"], str) or not result["model_version"]:
        raise ValueError("Result must identify a MedNIST class and model artifact.")
    validate_score(result["confidence"], "confidence")
    elapsed = result["inference_time_ms"]
    if type(elapsed) not in (float, int) or elapsed < 0 or not math.isfinite(elapsed):
        raise ValueError("inference_time_ms must be finite and nonnegative.")
    if type(result["review_required"]) is not bool:
        raise ValueError("review_required must be a boolean.")

    target = folder / "output.json"
    temporary = None
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.chmod(0o644)
        temporary.replace(target)
    except OSError as exc:
        raise OSError(f"Cannot write MedNIST result to {target}: {exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


class LoaderOperator(Operator):
    def __init__(self, fragment, *args, input_path: Path, **kwargs):
        self.input_path = input_path
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.output("image")

    def compute(self, op_input, op_output, context):
        op_output.emit(load_image(self.input_path), "image")


class InferenceOperator(Operator):
    def __init__(self, fragment, *args, model_path: Path, device: torch.device, **kwargs):
        path = model_file(model_path)
        with path.open("rb") as stream:
            self.version = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
        self.device = device
        self.model = torch.jit.load(str(path), map_location=device).eval()
        print(f"Loaded {path.name} ({self.version}) on {device}", flush=True)
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("image")
        spec.output("prediction")

    def compute(self, op_input, op_output, context):
        image = op_input.receive("image")
        tensor = preprocess(image.asnumpy()).to(self.device)
        with torch.inference_mode():
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            start = time.perf_counter_ns()
            logits = self.model(tensor)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed = (time.perf_counter_ns() - start) / 1_000_000
            prediction, confidence = classify(logits)
        op_output.emit(
            {
                "image": image.metadata()["filename"],
                "prediction": prediction,
                "confidence": confidence,
                "model_version": self.version,
                "inference_time_ms": elapsed,
            },
            "prediction",
        )


class ConfidenceCheckOperator(Operator):
    def __init__(self, fragment, *args, threshold: float, **kwargs):
        validate_score(threshold, "threshold")
        self.threshold = threshold
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("prediction")
        spec.output("result")

    def compute(self, op_input, op_output, context):
        op_output.emit(add_review_flag(op_input.receive("prediction"), self.threshold), "result")


class ResultWriterOperator(Operator):
    def __init__(self, fragment, *args, output_folder: Path, **kwargs):
        self.output_folder = output_folder
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("result")

    def compute(self, op_input, op_output, context):
        path = write_result(op_input.receive("result"), self.output_folder)
        print(f"Wrote {path}", flush=True)
