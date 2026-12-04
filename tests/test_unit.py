import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from monai.deploy.core import Image
from PIL import Image as PILImage

from intensity_clipping_operator import IntensityClippingOperator, clip_intensity
from operators import CLASSES, add_review_flag, classify, load_image, preprocess, write_result

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_clip_boundaries_and_dtype(dtype):
    source = np.array([[[-0.2, 0.05, 0.12], [0, 0.15, 1]]], dtype=dtype)
    output = clip_intensity(source, 0, 0.12)
    assert output.dtype == source.dtype
    assert output.shape == source.shape
    np.testing.assert_array_equal(output, [[[0, dtype(0.05), dtype(0.12)], [0, dtype(0.12), dtype(0.12)]]])
    assert source[0, 1, 2] == 1


@pytest.mark.parametrize(
    ("array", "lower", "upper", "error"),
    [
        (None, 0, 1, TypeError),
        (np.zeros((3, 3, 3), dtype=np.uint8), 0, 1, TypeError),
        (np.zeros((3, 3)), 0, 1, ValueError),
        (np.full((2, 2, 3), np.nan), 0, 1, ValueError),
        (np.empty((0, 0, 3)), 0, 1, ValueError),
        (np.ones((1, 1, 3)), 0.5, 0.1, ValueError),
        (np.ones((1, 1, 3)), 0, np.inf, ValueError),
    ],
)
def test_invalid_clipping(array, lower, upper, error):
    with pytest.raises(error):
        clip_intensity(array, lower, upper)


def test_clipping_adapter_preserves_image_metadata():
    # Fake only the port contexts. The graph integration test uses actual Holoscan ports.
    image = Image(np.ones((2, 2, 3)), metadata={"spacing": (1, 2)})
    emitted = {}
    IntensityClippingOperator.compute(
        SimpleNamespace(lower=0, upper=0.1),
        SimpleNamespace(receive=lambda port: image if port == "in1" else None),
        SimpleNamespace(emit=lambda value, port: emitted.update({port: value})),
        None,
    )
    assert emitted["out1"].metadata() == image.metadata()
    assert emitted["out1"].metadata() is not image.metadata()
    np.testing.assert_array_equal(emitted["out1"].asnumpy(), np.full((2, 2, 3), 0.1))


@pytest.mark.parametrize(("confidence", "threshold", "review"), [(0.79, 0.8, True), (0.8, 0.8, False), (0.81, 0.8, False), (0, 0, False), (1, 1, False)])
def test_review_policy(confidence, threshold, review):
    prediction = {"confidence": confidence, "prediction": "CXR"}
    assert add_review_flag(prediction, threshold) == {**prediction, "review_required": review}


@pytest.mark.parametrize(("confidence", "threshold"), [(1.1, 0.8), (0.5, float("nan")), (-1, 0.8), (0.1, -0.5), (True, 0.8), (0.5, float("inf"))])
def test_invalid_probability(confidence, threshold):
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        add_review_flag({"confidence": confidence}, threshold)


def test_preprocessing_uses_grayscale_and_min_max(tmp_path):
    array = np.full((64, 64), 25, dtype=np.uint8)
    array[0, :3] = [100, 50, 25]
    path = tmp_path / "image.png"
    PILImage.fromarray(array).convert("RGB").save(path)
    image = load_image(tmp_path)
    tensor = preprocess(image.asnumpy())
    assert image.metadata() == {"filename": "image.png"}
    assert tensor.shape == (1, 1, 64, 64) and tensor.dtype == torch.float32
    torch.testing.assert_close(tensor[0, 0, 0, :3], torch.tensor([1, 1 / 3, 0]))


@pytest.mark.parametrize("index", range(6))
def test_class_mapping_and_single_softmax(index):
    logits = torch.zeros((1, 6))
    logits[0, index] = 2
    expected = np.exp(2) / (5 + np.exp(2))
    prediction, confidence = classify(logits)
    assert prediction == CLASSES[index]
    assert confidence == pytest.approx(expected)


def test_atomic_json_and_schema(tmp_path):
    prediction = {
        "image": "sample.jpeg", "prediction": "CXR", "confidence": 0.8,
        "model_version": "fixture", "inference_time_ms": 0.0, "review_required": False,
    }
    path = write_result(prediction, tmp_path / "out")
    assert json.loads(path.read_text()) == prediction
    with pytest.raises(ValueError, match="schema|contract"):
        write_result({"confidence": 0.8}, path.parent)
    with pytest.raises(OSError, match="Cannot write MedNIST result"):
        write_result(prediction, path)
    assert list(path.parent.iterdir()) == [path]
