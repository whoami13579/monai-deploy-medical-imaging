# Assignment verification matrix

Slide numbers refer to the numbers printed on the local lecture slides. Commands assume setup and asset verification are complete. MAP comparisons are rerun by `python -m pytest -m deployment`.

| Requirement | Slides | Implementation | Verification command | Recorded evidence | Status |
| --- | --- | --- | --- | --- | --- |
| Environment inspection and compatible SDK | 7, 9 | `requirements.lock`, `scripts/environment.sh` | `bash scripts/environment.sh` | [Environment](../evidence/environment/environment.log), [upstream checks](../evidence/environment/upstream-verification.log) | PASS |
| Official Simple App local → package → run | 9 | `upstream/simple_imaging_app` | `bash scripts/run_local.sh simple-baseline`; `bash scripts/package_map.sh simple-baseline`; `bash scripts/run_map.sh simple-baseline` | [Local](../evidence/lab1/baseline.log), [MAP](../evidence/lab3/simple-baseline/) | PASS |
| Checkpoint 1 · Unmodified Simple Imaging runs | 18 | `upstream/simple_imaging_app/app.py` | `bash scripts/run_local.sh simple-baseline` | [Log](../evidence/lab1/baseline.log), [PNG](../evidence/lab1/baseline.png) | PASS |
| Checkpoint 2 · Modification runs | 19 | `apps/simple_imaging/` | `bash scripts/run_local.sh simple-modified` | [Diff](../evidence/lab1/baseline-vs-modified.diff), [log](../evidence/lab1/modified.log), [PNG](../evidence/lab1/modified.png) | PASS |
| Baseline and modified image comparison | 20 | `scripts/compare.py`, `scripts/render_lab1.py` | `python scripts/compare.py lab1 evidence/lab1/baseline.png evidence/lab1/modified.png` | [Measurements](../evidence/lab1/comparison.json), [montage](../evidence/lab1/comparison.png) | PASS |
| Operator port mapping | 17, 19–20, 25 | `apps/*/app.py` | `python -m pytest -m integration` | [Port contracts](operators.md), [tests](../evidence/tests/integration.log) | PASS |
| Lab 1 inference-reuse discussion | 20 | `docs/homework-report.md` §6 | Review §6 | [Report](homework-report.md) | PASS |
| Checkpoint 3 · Pretrained MedNIST local inference | 21–23 | `upstream/mednist_classifier_monaideploy/` | `bash scripts/download_assets.sh`; `bash scripts/run_local.sh mednist` | [Checksum](../evidence/lab2/assets.sha256), [baseline JSON](../evidence/lab2/official/baseline.json) | PASS |
| Checkpoint 4 · Four operators | 25 | `apps/mednist/app.py`, `operators.py` | `bash scripts/run_local.sh mednist` | [Refactored log](../evidence/lab2/official/refactored.log), [comparison](../evidence/lab2/comparison.json) | PASS |
| Structured JSON and model contract | 23–24 | `apps/mednist/operators.py` | `python -m pytest -m unit`; `bash scripts/run_local.sh mednist` | [JSON](../evidence/lab2/official/refactored.json), [raw model output](../evidence/lab2/model-inspection.log) | PASS |
| Confidence and review flag | 24–25 | `ConfidenceCheckOperator` | `python -m pytest -m unit`; `bash scripts/run_local.sh mednist` | [0.8](../evidence/lab2/official/refactored.json), [0.1](../evidence/lab2/policy-low/refactored.json) | PASS |
| Checkpoint 5 · Simple MAP images | 28–29 | `app.yaml`, `scripts/package_map.sh` | `bash scripts/package_map.sh simple-baseline`; same for simple-modified | [Baseline MAP](../evidence/lab3/simple-baseline/), [modified MAP](../evidence/lab3/simple-modified/) | PASS |
| Checkpoint 6 · Simple MAP execution | 30 | `scripts/run_map.sh` | `bash scripts/run_map.sh simple-baseline`; same for simple-modified | [Deployment test](../evidence/tests/deployment.log) | PASS |
| MAP manifest inspection | 30–31 | `scripts/package_map.sh` | `docker run --rm "$TAG" show` (actual tag in run output) | [MAP logs](../evidence/lab3/) | PASS |
| Local versus MAP comparison | 30, 32 | `scripts/compare.py`, `tests/test_deployment.py` | `python -m pytest -m deployment` | [Comparisons and outputs](../evidence/lab3/), [tests](../evidence/tests/deployment.log) | PASS |
| MedNIST after-class MAP work | 31–32 | `apps/mednist/`, `scripts/package_map.sh` | `bash scripts/package_map.sh mednist`; `bash scripts/run_map.sh mednist` | [MedNIST MAP](../evidence/lab3/mednist/) | PASS |
| Step-by-step homework report | 31 | `docs/homework-report.md`, `scripts/render_report.py` | `python scripts/render_report.py /path/to/NotoSansTC.ttf` | [Traditional Chinese PDF](homework-report.pdf) | PASS |
