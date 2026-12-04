import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".assets/classifier.zip"
SAMPLE = ROOT / ".assets/input/AbdomenCT_007000.jpeg"
pytestmark = pytest.mark.integration


def run(app, image, output, model=MODEL, threshold="0.8"):
    return subprocess.run(
        [sys.executable, str(ROOT / app)],
        env={
            **os.environ,
            "HOLOSCAN_INPUT_PATH": str(image), "HOLOSCAN_OUTPUT_PATH": str(output),
            "HOLOSCAN_MODEL_PATH": str(model), "MEDNIST_THRESHOLD": threshold,
        },
        cwd=ROOT, text=True, capture_output=True, timeout=120,
    )


@pytest.mark.parametrize("app", ["upstream/simple_imaging_app/app.py", "apps/simple_imaging/app.py"])
def test_simple_real_graph(app, tmp_path):
    image = ROOT / "upstream/simple_imaging_app/input"
    result = run(app, image, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    with Image.open(tmp_path / "final_output.png") as output:
        assert output.mode == "RGB"
        assert np.asarray(output).max() > 0
        if app.startswith("apps/"):
            assert np.asarray(output).max() <= 30


@pytest.mark.skipif(not MODEL.is_file(), reason="Run scripts/download_assets.sh to install the official model.")
def test_mednist_real_graph_and_review(tmp_path):
    original = run("upstream/mednist_classifier_monaideploy/mednist_classifier_monaideploy.py", SAMPLE, tmp_path / "original")
    assert original.returncode == 0, original.stdout + original.stderr
    base = json.loads((tmp_path / "original/output.json").read_text())
    for threshold, review in [("0.8", True), ("0.1", False)]:
        output = tmp_path / threshold
        result = run("apps/mednist", SAMPLE, output, threshold=threshold)
        assert result.returncode == 0, result.stdout + result.stderr
        record = json.loads((output / "output.json").read_text())
        assert record["prediction"] == base == "AbdomenCT"
        assert record["image"] == SAMPLE.name
        assert record["model_version"].startswith("sha256:cf96d5f9")
        assert 0.1 <= record["confidence"] < 0.8
        assert record["inference_time_ms"] > 0
        assert record["review_required"] is review


@pytest.mark.parametrize(
    ("problem", "expected"),
    [
        ("missing-model", "TorchScript model not found"),
        ("missing-image", "Image file not found"),
        ("invalid-image", "Cannot decode image"),
        ("threshold", "MEDNIST_THRESHOLD must be a number"),
    ],
)
def test_mednist_errors(problem, expected, tmp_path):
    if problem in ("invalid-image", "missing-image") and not MODEL.is_file():
        pytest.skip("To test the loader in the actual graph, install the official model.")
    image = tmp_path / "image.jpeg"
    if problem == "invalid-image":
        image.write_text("invalid JPEG")
    output = tmp_path / "output"
    result = run(
        "apps/mednist", image, output,
        model=tmp_path / "missing.zip" if problem == "missing-model" else MODEL,
        threshold="oops" if problem == "threshold" else "0.8",
    )
    assert expected in result.stderr + result.stdout
    assert result.returncode != 0
    assert not (output / "output.json").exists()
