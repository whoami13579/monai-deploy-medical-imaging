"""Summarize actual classifications and verify the baseline/refactor agreement."""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/lab2")
first = ("official", "AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT")
rows = []
for sample in first:
    baseline = json.loads((root / sample / "baseline" / "output.json").read_text())
    result = json.loads((root / sample / "refactored" / "output.json").read_text())
    if baseline != result["prediction"]:
        raise SystemExit(f"{sample}: baseline {baseline} differs from {result['prediction']}")
    rows.append({"sample": sample, "baseline": baseline, **result})

policy = json.loads((root / "policy-low" / "refactored" / "output.json").read_text())
if rows[0]["review_required"] is not True or policy["review_required"] is not False:
    raise SystemExit("The official sample did not exercise both confidence policy branches.")
print(json.dumps({"samples": rows, "policy_threshold_0.1": policy}, indent=2))
