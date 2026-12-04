import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.deployment


@pytest.mark.parametrize("variant", ["simple-baseline", "simple-modified", "mednist"])
def test_packaged_map(variant, tmp_path):
    runs = Path(os.environ.get("HOMEWORK_RUNS", "runs"))
    tag_file = runs / "maps" / variant / "tag.txt"
    assert tag_file.is_file(), f"Build first with scripts/package_map.sh {variant}"
    tag = tag_file.read_text().strip()
    manifest = subprocess.run(["docker", "run", "--rm", tag, "show"], capture_output=True, text=True, check=True)
    assert '"resources"' in manifest.stdout and '"command"' in manifest.stdout
    if variant == "mednist":
        kind = "mednist-map"
        image = ".assets/input"
        local = runs / "lab2/official/refactored/output.json"
        output_name = "output.json"
        assert '"classifier"' in manifest.stdout
    else:
        kind = "simple-map"
        image = "upstream/simple_imaging_app/input"
        local = runs / "lab1" / variant.removeprefix("simple-") / "final_output.png"
        output_name = "final_output.png"
    subprocess.run(
        ["monai-deploy", "run", tag, "-i", image, "-o", str(tmp_path), "--rm"],
        cwd=ROOT, timeout=180, check=True,
    )
    compared = subprocess.run(
        [sys.executable, "scripts/compare.py", kind, str(local), str(tmp_path / output_name)],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    report = json.loads(compared.stdout)
    if kind == "simple-map":
        assert report["changed_pixels"] == 0
    else:
        assert report["prediction"] == "AbdomenCT"
