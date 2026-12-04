# MONAI Deploy 醫學影像部署作業

**執行日期**　2026 年 12 月 4 日 · **基準版本**　MONAI Deploy App SDK 3.5.0

## 1. 作業目標與背景

依據本機講義《20261201_MONAI_Deploy.pdf》投影片 7、9、17–32，執行官方範例、擴充 Operators、整合預訓練模型，並以 MAP 交付及核對本機與容器輸出。MedNIST 是教學用影像類型分類器，無疾病診斷用途。本次沒有訓練模型或調整權重。

## 2. 開發與執行環境

| 項目 | 實測環境 |
| --- | --- |
| 主機 | Windows 11（10.0.26300.9974）、WSL2 Ubuntu 26.04.1 LTS x86_64 |
| GPU | NVIDIA GeForce GTX 1660，6 GiB、Windows 驅動 610.88 |
| 容器 | Docker Desktop 4.89.0、Engine 29.7.2、NVIDIA runtime |
| Python | CPython 3.12.10，隔離虛擬環境 |
| SDK | MONAI Deploy 3.5.0、holoscan-cu12 3.10.0、holoscan-cli 3.10.0 |
| 應用 | MONAI 1.5.1、NumPy 1.26.4、scikit-image 0.25.2、Pillow 11.3.0 |
| 本機推論 | PyTorch 2.8.0+cpu。CUDA Runtime wheel 12.8.90 提供 SDK 函式庫 |

以 `bash scripts/setup.sh` 建置隔離環境，並以 `bash scripts/environment.sh` 紀錄 NVIDIA、Docker、CLI、套件及 `pip check`。SDK 支援 Python 3.10–3.13，Holoscan wheel 要求 NumPy <2。SDK 的 Python 模組叫 `holoscan`，其安裝的 distribution 名稱為 `holoscan-cu12`。`pip check` 回報無相依性錯誤。

上游 commit 為 `b37d0946c9b2d2e8d52e7a85134599e07e2079cf`（tag 3.5.0）。以 `sha256sum -c upstream/SHA256SUMS` 驗證未改動的兩份範例。原始講義留在本機。

## 3. MONAI Deploy 系統架構

`Application.compose()` 建立 Operators 並以 `add_flow()` 對接 ports。來源端 `CountCondition(1)` 讓單影像任務只執行一次。Holoscan scheduler 依 port 可用性執行節點。`HOLOSCAN_*` 設定輸入、模型及輸出路徑。Packager 以程式、YAML、依賴與權重生成 MAP。Runner 讀取 `app.json`、`pkg.json` 並配置資源及掛載。

```text
Simple baseline   JPEG → Sobel → Median → Gaussian → PNG
Simple extension  JPEG → Sobel → Median → Clipping → Gaussian → PNG
MedNIST           JPEG → Loader → Inference → ConfidenceCheck → Writer → JSON
```

## 4. Lab 1：官方 Simple Imaging App

```bash
bash scripts/run_local.sh simple-baseline
```

入口為 `upstream/simple_imaging_app/app.py`。Sobel 讀取官方 JPEG、保留前三通道並計算梯度。Median 使用上游預設 footprint。Gaussian 以 sigma 0.2 及 channel axis 2 平滑，轉成 PNG。Sobel 的 `out1` 連到 Median 的 `in1`，Median 同樣連到 Gaussian。Gaussian 的 `out1` 為可選 port，檔案由該 Operator 寫入。真實 graph 排程三個節點，`final_output.png` 為 512×416×3（H×W×C）、uint8，最大值 88。證據見 `evidence/lab1/baseline.log` 與 `baseline.png`。

## 5. Lab 1：Operator 修改與擴充

```bash
bash scripts/run_local.sh simple-modified
```

將 `apps/simple_imaging/median_operator.py` 改用 5×5×1 footprint，擴大空間鄰域且避免中值濾波跨 RGB 通道。新增 `intensity_clipping_operator.py`，以 `OperatorSpec` 宣告 `in1`、`out1`，在 `compute()` 接收、限制並送出資料。上下界取 0、0.12，以限制較強的邊緣幅值。接受非空、有限、H×W×3 浮點陣列並保留 shape、dtype。若輸入為 SDK `Image`，新物件也保留 metadata。官方實際資料流為 ndarray，此輸入的中間 dtype 為 float64。

```text
Sobel.out1 → Median.in1     Median.out1 → Clipping.in1
Clipping.out1 → Gaussian.in1     Gaussian → final_output.png
```

## 6. Lab 1：結果比較與問題回答

<img src="../evidence/lab1/comparison.png" width="495" alt="官方輸入、原版輸出與修改版輸出" />

PNG 維度及 dtype 一致。106,238 個像素至少有一個通道改變，通道最大絕對差 62，平均絕對差 1.8865。修改版最大值為 30，26,970 個中間通道值超過裁切上界。`scripts/render_lab1.py` 另行重建中間階段並對照 graph 的實際 PNG，逐像素相同。實質變更收錄在 `evidence/lab1/baseline-vs-modified.diff`。

<img src="../evidence/lab1/stages.png" width="495" alt="四個運算階段的中間結果" />

**若改用 AI inference，哪些 Operators 可保留？** Sobel 同時執行讀檔及邊緣偵測，宜抽出 Loader 保留畫素與必要 metadata。Median、Clipping、Gaussian 在模型要求相同前處理，或輸出是適合平滑的影像時可以重用。其他情況應停用或改用模型指定 transform。分類模型接收 Tensor、輸出結構化結果，需加入 Inference 與 ResultWriter。現有 Gaussian 只寫 RGB PNG，其輸入契約不接受分類結果。

## 7. Lab 2：MedNIST 預訓練模型

```bash
bash scripts/download_assets.sh
bash scripts/run_local.sh mednist
```

官方 prebuilt notebook 使用的 ZIP 透過有權限的 Drive 帳號下載，依 Drive metadata 核對 28,567,284 bytes 的 archive SHA-256，再驗證 `classifier.zip` 與官方樣本 SHA-256。版本欄使用模型完整 SHA-256。TorchScript archive format 3 是序列化格式版本。官方 ZIP 無個別模型授權文件，模型僅用於本機及本機 MAP。MedNIST 教學資料由 Bradley J. Erickson 醫師與 Mayo Clinic 提供，授權 CC BY-SA 4.0。從 Project MONAI 0.8.1 測試資料再抽取六類各一張，checksum 紀錄在 `scripts/assets.sha256`。

原版 `mednist_classifier_monaideploy.py` 以官方樣本輸出 `"AbdomenCT"`。此 commit 還將結果傳到 `DICOMTextSRWriterOperator`，實際排程三個節點。以相同模型逐張執行，原版與重構預測 7/7 一致。

## 8. Lab 2：四個 Operators 的重構設計

| Operator | 傳送的 port | 執行契約 |
| --- | --- | --- |
| Loader | image | 驗證單張 64×64 JPEG／PNG，轉 uint8 灰階並保存檔名 |
| Inference | prediction | 保留 MONAI channel 與 min-max 正規化，float32 (1,1,64,64) |
| ConfidenceCheck | result | 驗證分數及門檻，加入布林 review flag |
| ResultWriter | output.json | 驗證六個欄位，以同目錄暫存檔原子置換 |

程式位於 `apps/mednist/app.py` 與 `operators.py`。Inference 依 CUDA 可用性或設定選 device，於該 device 載入 TorchScript 並呼叫 `eval()`、`inference_mode()`。計時只涵蓋 forward，CUDA 前後同步。模型最終為 Linear。官方影像原始六個輸出含負數，總和約 −0.1114。Softmax 只做一次，取最大值並依原始順序查類別索引。證據見 `evidence/lab2/model-inspection.log`。

## 9. Lab 2：Confidence Check 與 JSON 輸出

預設 0.8 為本作業自選門檻，模型分數無臨床校準。嚴格小於門檻標記 `true`，相等為 `false`。官方樣本在 0.8 時標記複核。改用 0.1 時，使用同一模型與影像真正再推論，結果為 `false`。兩次使用同一 schema、分別測量時間。

```json
{
  "image": "AbdomenCT_007000.jpeg",
  "prediction": "AbdomenCT",
  "confidence": 0.19369415938854218,
  "model_version": "sha256:cf96d5f9fe661c7326cbdb8d764a730476a59ab7cb31b2a252f922546c6e5319",
  "inference_time_ms": 396.530872,
  "review_required": true
}
```

| 輸入類別或樣本 | 原版與重構共同預測 | Confidence | 複核 |
| --- | --- | --- | --- |
| 官方 AbdomenCT | AbdomenCT | 0.193694 | true |
| AbdomenCT | AbdomenCT | 0.191234 | true |
| BreastMRI | AbdomenCT | 0.191212 | true |
| CXR | AbdomenCT | 0.217248 | true |
| ChestCT | Hand | 0.176133 | true |
| Hand | AbdomenCT | 0.210241 | true |
| HeadCT | AbdomenCT | 0.206403 | true |

每類取一張是流程覆蓋，多張預測與資料夾標籤不符。逐張 JSON、log 與門檻切換結果均在 `evidence/lab2/`。

<img src="../evidence/screenshots/lab2.png" width="440" alt="MedNIST 本機真實推論與兩種複核結果" />

## 10. Lab 3：Simple Imaging MAP 封裝與執行

```bash
bash scripts/package_map.sh simple-baseline
bash scripts/run_map.sh simple-baseline
bash scripts/package_map.sh simple-modified
bash scripts/run_map.sh simple-modified
```

CLI 3.10.0 預設 CUDA 13，封裝明確指定 `--cuda 12`、`--sdk-version 3.5.0`、`--platform x86_64`。原版保留上游 Python 程式與 YAML，暫存目錄採兩版共用的 pinned requirements。修改版使用 `apps/simple_imaging/app.yaml`、`requirements.txt` 與 `__main__.py`。從 Docker 查詢完整 tag，以 `docker run --rm "$TAG" show` 讀取 manifest，再由 Runner 掛載相同輸入。

兩個 MAP 使用 CUDA 12.8.1／Ubuntu 24.04 基底。實際 tags 為 `homework-simple-baseline-x64-workstation-dgpu-linux-amd64:1.0` 及 `homework-simple-modified-x64-workstation-dgpu-linux-amd64:1.0`。兩個 Runner 均成功產生 PNG，manifest、完整命令與 log 見 `evidence/lab3/`。

<img src="../evidence/screenshots/simple-maps.png" width="495" alt="Simple Imaging MAP 的真實執行紀錄截圖" />

## 11. Lab 3：MedNIST MAP 封裝與執行

```bash
bash scripts/package_map.sh mednist
bash scripts/run_map.sh mednist
```

將真實模型經 `--models .assets/classifier.zip` 封裝進標準模型目錄。InferenceOperator 在 MAP 的 `HOLOSCAN_MODEL_PATH` 目錄找唯一的 `classifier.zip`。本機也支援直接指定檔案。Runner 使用與本機相同的官方 AbdomenCT JPEG 與預設門檻。

實際 image tag 為 `homework-mednist-x64-workstation-dgpu-linux-amd64:1.0`。manifest 將模型列為 `/opt/holoscan/models/classifier`，容器中的權重 SHA-256 與官方檔案完全相同。Ubuntu 24.04 容器使用 Python 3.12.3、PyTorch 2.8.0+cpu，真實推論結果 AbdomenCT，confidence 0.193694174，review_required 為 true。CUDA wheel 建置嘗試中斷或取消後，採用本機已驗證的 CPU 推論 wheel。MAP 仍採 CUDA 12 dGPU 平台與標準 Runner。

## 12. Local vs MAP 結果比較

`scripts/compare.py` 核對 RGB 解碼後每個像素是否相同，另列 PNG bytes 比較。MedNIST 核對檔名、模型 SHA-256、類別及 review flag 完全相同，confidence 絕對差允許 ≤ 10⁻⁶，以涵蓋浮點計算差。各自測量 forward 時間。

| 應用 | 實際 Local vs MAP 結果 |
| --- | --- |
| Simple Imaging 原版 | 0 像素差異、最大絕對差 0、PNG bytes 相同 |
| Simple Imaging 修改版 | 0 像素差異、最大絕對差 0、PNG bytes 相同 |
| MedNIST | AbdomenCT、兩端皆需複核、confidence 絕對差 1.49011612e-08 |

官方樣本的 forward 實測時間，本機 396.531 ms，MAP 383.181 ms。逐項結果見 `evidence/lab3/*/comparison.json`。

## 13. Unit、Integration 與 Deployment Tests

| 類別 | 驗證 | 結果 |
| --- | --- | --- |
| Unit | 裁切、邊界、metadata、前處理、六類索引、JSON、寫入錯誤 | 29 通過 |
| Integration | SDK graph、真正模型、門檻切換、遺失或無效輸入 | 7 通過 |
| Deployment | 執行三個 MAP、核對 manifest 與輸出 | 3 通過 |

以 `python -m pytest -m unit`、`-m integration`、`-m deployment` 分別執行。單元測試只以替身隔離 metadata port context，並用合成 logits 與門檻測試邊界。Integration 與 Deployment 走真實 SDK 路徑。

## 14. 遇到的問題與解決方法

- 初次載入 Holoscan 時找不到 `libcudart.so.12`。在隔離環境安裝 CUDA Runtime wheel，啟動腳本補入 wheel 與 WSL driver 的 library 搜尋路徑。
- 公開教學頁所指 Drive 連結受管控。採用有權限的 notebook archive，並與公開資料集個別驗證 SHA-256。
- Docker 初次解析 registry 失敗。重試後取得 BuildKit 與 CUDA 12 base。CLI 產生的 Dockerfile 升級 pip 到 26.3，Ubuntu 24.04 launcher 發生 `ImportError`，MAP requirements 固定 pip 25.3。
- Docker Desktop 提供 NVIDIA runtime。WSL 發行版內缺 Runner 檢查的 `nvidia-ctk`。以官方套件解出 CLI 至專案忽略目錄，原 Docker 設定無需修改。
- Runner 3.10 的 -i 只接受目錄。單張 MedNIST JPEG 複製到獨立暫存目錄，檔名與 bytes 保留。加入 pydicom 等已在本機驗證的依賴，以處理 MONAI 載入時自動發現 SDK DICOM decoder 的匯入需求。

## 15. 結論與限制

六個 Checkpoints 皆通過。已執行保留上游程式的 Simple Imaging 原版、四節點修改版、官方模型分類與重構版，並完成三個 MAP 的封裝及端到端核對。最終測試共 39 項通過、0 失敗、0 跳過。

PNG、JSON、manifest 與測試 transcript 為主要證據。截圖在 WSLg X11 視窗內顯示實際 transcript 後逐窗擷取，完整檔案位於 `evidence/`。模型分數與逐張分類只適用教學流程及契約驗證。模型授權未能從 archive 單獨確認，GitHub 只提供 checksum 與下載來源。實測平台限 x86_64 WSL2／Docker Desktop。

## 16. 參考資料

- 《20261201_MONAI_Deploy.pdf》，本機講義，投影片 7、9、17–32。
- [Project MONAI Deploy App SDK 3.5.0 上游 commit](https://github.com/Project-MONAI/monai-deploy-app-sdk/tree/b37d0946c9b2d2e8d52e7a85134599e07e2079cf)
- [SDK 3.5.0 文件與範例](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/3.5.0/)
- [官方 MedNIST 預訓練範例](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/3.5.0/notebooks/tutorials/02_mednist_app-prebuilt.html)
- [Project MONAI MedNIST 資料集](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/tag/0.8.1) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
