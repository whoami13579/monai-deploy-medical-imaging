# MONAI Deploy medical imaging homework

This project implements and verifies the three MONAI Deploy homework labs on **App SDK 3.5.0**. It extends the official Simple Imaging graph, runs a pretrained MedNIST TorchScript model through a four-operator graph, and packages the applications with the MONAI Deploy Packager. MedNIST classifies teaching images by type and has no disease diagnosis role.

[Traditional Chinese report (PDF)](docs/homework-report.pdf) · [Report source](docs/homework-report.md) · [Requirement matrix](docs/verification.md) · [Execution evidence](evidence/) · [Screenshots](evidence/screenshots/)

## Reproduce

Use an x86_64 Ubuntu or WSL2 environment with `uv`, Docker with Buildx, and NVIDIA GPU support for the dGPU MAPs. The isolated host lock uses Python 3.12.10, SDK 3.5.0, Holoscan CUDA 12 and CLI 3.10.0, NumPy 1.26.4, MONAI 1.5.1 and PyTorch 2.8.0+cpu. On WSL2 with Docker Desktop GPU access and no local `nvidia-ctk`, `bash scripts/setup_wsl_ctk.sh` extracts NVIDIA's genuine CLI under `.assets/` for the Runner's version check.

```bash
bash scripts/setup.sh
bash scripts/environment.sh
bash scripts/download_assets.sh
```

The first asset command checks the official notebook archive, then downloads the six-category licensed MedNIST dataset if required. If Drive prompts for access, download [mednist_classifier_data.zip from the official notebook](https://drive.google.com/file/d/1IoEJZFFixcNtPPKeKZfD_xSJSFQCbawl/view) using an account with access and pass the archive path to `bash scripts/download_assets.sh /path/to/mednist_classifier_data.zip`. The script checks both archives and each selected file against pinned SHA-256 values. Alternatively, place the authorized archive under `.assets/` before running the script.

### Labs 1 and 2

```bash
bash scripts/run_local.sh simple-baseline
bash scripts/run_local.sh simple-modified
bash scripts/run_local.sh mednist
```

Outputs and logs go under `runs/`. The Simple Imaging extension uses a 5×5×1 spatial median footprint and a [0, 0.12] intensity clamp. MedNIST processes one 64×64 JPEG or PNG and uses the original order AbdomenCT, BreastMRI, CXR, ChestCT, Hand, HeadCT. Set `MEDNIST_THRESHOLD` when invoking the application directly. The default is 0.8 and a score equal to the threshold clears review. The script executes the official example and six class-labeled samples, then lowers the threshold to 0.1 and repeats the official image to demonstrate the other policy outcome.

```mermaid
flowchart LR
    J["JPEG"] --> S["Sobel"]
    S -->|"out1 → in1"| M["Median"]
    M -->|"out1 → in1 · baseline"| G["Gaussian"]
    M -->|"out1 → in1 · modified"| C["IntensityClipping"]
    C -->|"out1 → in1"| G
    G --> P["final_output.png"]
```

```mermaid
flowchart LR
    A["JPEG / PNG"] --> L["Loader"]
    L -->|"image → image"| I["Inference"]
    I -->|"prediction → prediction"| C["ConfidenceCheck"]
    C -->|"result → result"| W["ResultWriter"]
    W --> O["output.json"]
```

[Full port contracts](docs/operators.md)

### Lab 3 and tests
The Runner mounts directories. For a MedNIST file argument, the wrapper stages one file with its original name in a temporary directory.

```bash
for variant in simple-baseline simple-modified mednist; do
    bash scripts/package_map.sh "$variant"
    bash scripts/run_map.sh "$variant"
done

source scripts/common.sh
python -m pytest -m unit
python -m pytest -m integration
python -m pytest -m deployment
```

The wrapper calls `monai-deploy package` with `--platform x86_64 --cuda 12 --sdk-version 3.5.0`, queries Docker for the exact generated tag and runs `docker run --rm "$TAG" show`. `run_map.sh` passes the observed tag to the real Runner. Docker build logs, manifests, and results go to `runs/maps/`. Deployment tests rerun the actual MAPs and compare with local artifacts. Run `bash scripts/run_all.sh` after setup to execute the full sequence.

```bash
python scripts/compare.py simple-map runs/lab1/baseline/final_output.png \
    runs/maps/simple-baseline/result/final_output.png
python scripts/compare.py mednist-map runs/lab2/official/refactored/output.json \
    runs/maps/mednist/official/output.json
```

## Measured results

- Simple Imaging produced 512×416 RGB PNGs. Changing the graph changed 106,238 pixels, with a maximum channel delta of 62.
- The original and refactored MedNIST predictions matched on 7/7 images. The official sample predicted `AbdomenCT` with confidence 0.193694 and review required at 0.8. A repeat at threshold 0.1 cleared the review flag.
- Both Simple Imaging MAPs produced byte-identical PNGs. The MedNIST MAP ran the same pretrained model on CPU and matched the local prediction, review flag and model hash. The confidence difference was 1.49011612e-08.
- Passed 29 unit, 7 integration and 3 deployment tests, with zero failures or skips in the final run.

The selected MedNIST images span all six labels. Several predictions disagree with the dataset labels. The reported confidence is the maximum Softmax score and has no clinical calibration. Docker validation covers the stated x86_64 WSL2 environment.

## Report generation

The PDF renderer uses WeasyPrint with Pango and a complete Traditional Chinese OpenType font, such as Noto Sans CJK TC. Install the renderer in its own virtual environment.

```bash
uv venv .assets/report-venv
uv pip install --python .assets/report-venv/bin/python \
  weasyprint==67.0 markdown-it-py==4.0.0 fonttools==4.61.1
.assets/report-venv/bin/python scripts/render_report.py /path/to/NotoSansCJKtc-Regular.otf
```

For a private copy, create `submission/student.json` with `name` and `student_id` as strings. Pass `--student-info submission/student.json` to the same render command to write `submission/MONAI_Deploy_Homework.pdf`. Git ignores the entire submission directory.

## Repository layout and attribution

| Path | Contents |
| --- | --- |
| `upstream/` | Untouched examples and checksums from the SDK 3.5.0 tag |
| `apps/` | Extended Simple Imaging and four-operator MedNIST applications, YAML and MAP requirements |
| `scripts/` | Setup, asset verification, execution, comparisons, evidence and report tools |
| `tests/` | Unit, local integration and real MAP validation |
| `evidence/` | Version checks, outputs, manifests, logs, screenshots and test transcripts |
| `docs/` | Port contracts, report and traceability |

The upstream examples carry their Apache 2.0 copyright notices and were verified against commit `b37d0946c9b2d2e8d52e7a85134599e07e2079cf`. [Pinned Project MONAI source](https://github.com/Project-MONAI/monai-deploy-app-sdk/tree/b37d0946c9b2d2e8d52e7a85134599e07e2079cf) · [SDK 3.5.0 documentation](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/3.5.0/) · [Apache 2.0 license](LICENSE)

MedNIST teaching images were made available by Bradley J. Erickson, M.D., Ph.D., Department of Radiology, Mayo Clinic, under CC BY-SA 4.0. The official notebook provides the pretrained teaching artifact without a separate model license statement in the archive. The archive, model and downloaded dataset remain under the ignored `.assets/` directory. The Docker images stay local. [MedNIST dataset](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/tag/0.8.1) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [Prebuilt model tutorial](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/3.5.0/notebooks/tutorials/02_mednist_app-prebuilt.html)

## 繁體中文

本作業以 MONAI Deploy SDK 3.5.0 執行官方 Simple Imaging 與 MedNIST 範例。Lab 1 調整 Median 的空間濾波範圍並加入亮度裁切；Lab 2 以四個 Operators 區分讀檔、推論、複核與 JSON 寫入；Lab 3 以 SDK Packager 與 Runner 封裝及驗證。本機重現步驟為 `bash scripts/setup.sh`、`bash scripts/download_assets.sh`、`bash scripts/run_all.sh`。執行證據與可下載報告位於 [evidence](evidence/) 與 [作業報告 PDF](docs/homework-report.pdf)。
